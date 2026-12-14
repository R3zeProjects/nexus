#include "titan/watch.hpp"

#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <new>
#include <semaphore>
#include <sys/stat.h>
#include <unistd.h>

namespace titan::live::v1 {
namespace {
using M=g::Marker;
using R=g::Reason;
constexpr auto bad_path=std::unexpected(R::cancel_channel_error);
constexpr auto no_memory=std::unexpected(R::allocation_failed);
R marker_status(g::ProbeV1& input) noexcept {
    try {
        switch (input.marker()) {
        case M::absent: return R::ok;
        case M::present: return R::cancelled;
        default: return R::cancel_channel_error;
        }
    } catch (...) { return R::cancel_channel_error; }
}
} // namespace

Channel::~Channel() {
    if (parent_>=0) ::close(parent_);
}
Open<Channel> Channel::open(std::optional<View> path) noexcept {
    try {
        std::unique_ptr<Channel> owner(new Channel());
        if (!path) return owner;
        if (path->empty() || path->find('\0')!=View::npos) return bad_path;
        const auto split=path->rfind('/');
        if (split==View::npos) {
            owner->directory_=".";
            owner->leaf_=*path;
        } else {
            owner->directory_=path->substr(0,split ? split : 1);
            owner->leaf_=path->substr(split+1);
            if (split && owner->directory_.back()=='/') return bad_path;
        }
        const auto& leaf=owner->leaf_;
        if (leaf.empty() || leaf=="." || leaf=="..") return bad_path;
        owner->parent_=::open(owner->directory_.c_str(),O_DIRECTORY|O_CLOEXEC|O_RDONLY|O_NOFOLLOW);
        if (!owner->has_marker() || owner->marker()==M::failed) return bad_path;
        return owner;
    } catch (const std::bad_alloc&) { return no_memory; }
      catch (...) { return bad_path; }
}
g::Tick Channel::now() noexcept {
    using Clock=std::chrono::steady_clock;
    static_assert(Clock::is_steady && std::is_same_v<Clock::duration,std::chrono::nanoseconds>);
    return Clock::now().time_since_epoch().count();
}
M Channel::marker() noexcept {
    if (parent_<0) return M::absent;
    struct stat pinned{},current{},item{};
    if (::fstat(parent_,&pinned)!=0 || ::lstat(directory_.c_str(),&current)!=0 ||
        !S_ISDIR(current.st_mode) || pinned.st_dev!=current.st_dev || pinned.st_ino!=current.st_ino)
        return M::failed;
    if (::fstatat(parent_,leaf_.c_str(),&item,AT_SYMLINK_NOFOLLOW)!=0)
        return errno==ENOENT ? M::absent : M::failed;
    return S_ISREG(item.st_mode) ? M::present : M::failed;
}
// Gate::poll never requests resource telemetry. Missing probes must not claim available capacity.
g::Host Channel::host() { return {}; }
nexus::next::v1::Bytes Channel::gpu_free() { return {}; }

Watch::Watch(g::ProbeV1& input,bool marker)
    : port_{input,marker},gate_(std::in_place_type<g::Elapsed>,input,marker) {}

Open<Watch> Watch::start(g::ProbeV1& input,bool marker,int ms) noexcept {
    if (ms<1 || ms>g::max_timeout_ms) return std::unexpected(R::invalid_limits);
    try {
        std::unique_ptr<Watch> owner(new Watch(input,marker));
        if (auto why=owner->gate_.begin(ms);why!=R::ok) return std::unexpected(why);
        if (auto why=owner->gate_.poll();why!=R::ok) return std::unexpected(why);
        owner->observer_=std::jthread([p=owner.get()](std::stop_token quit){p->observe(quit);});
        return owner;
    } catch (const std::bad_alloc&) { return no_memory; }
      catch (...) { return std::unexpected(R::resource_check); }
}

void Watch::observe(std::stop_token quit) noexcept {
    std::binary_semaphore wake{0};
    std::stop_callback interrupt(quit,[&wake]{wake.release();});
    while (!quit.stop_requested() && !wake.try_acquire_for(std::chrono::milliseconds{1})) {
        if (gate_.poll()!=R::ok) {
            stop_.request_stop();
            return;
        }
    }
}
g::Reason Watch::finish() noexcept {
    if (outcome_) return *outcome_;
    observer_.request_stop();
    observer_.join();
    auto why=gate_.poll();
    // An active request may finish between two throttled marker polls.
    if (why==R::ok && port_.marker) why=marker_status(port_.input);
    if (why!=R::ok) stop_.request_stop();
    outcome_=why;
    return why;
}
} // namespace titan::live::v1

#include "titan/weights.hpp"
#include "nexus_next/model_source.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace titan::weights::v1 {
namespace nx = nexus::next::v1;
namespace {
using E = Error;
using Source = input::SourceV1;
using Cause = input::Error;
using Refusal = std::unexpected<Failure>;

Refusal reject(E code, Count position = 0) noexcept {
    return Refusal{Failure{code,Cause::ok,position}};
}
Refusal source_error(Cause cause, Count position = 0) noexcept {
    return Refusal{Failure{E::source,cause,position}};
}
Cause opening(nx::LoadError code) noexcept {
    using enum nx::LoadError;
    switch (code) {
    case unavailable: return Cause::model_not_found;
    case invalid_path: return Cause::invalid_model_path;
    case not_regular: return Cause::model_not_regular;
    case source_changed: return Cause::model_source_changed;
    default: return Cause::model_file_io_error;
    }
}
E budget(nx::BudgetError code) noexcept {
    using enum nx::BudgetError;
    switch (code) {
    case exhausted: return E::budget_exhausted;
    case stale_sample: case untrusted_sample: return E::stale_budget;
    case closed: return E::closed_budget;
    case allocation_failed: return E::allocation_failed;
    default: return E::internal_error;
    }
}
bool valid(const Options& o) noexcept {
    return o.bytes && o.bytes <= max_bytes && o.windows && o.windows <= max_windows;
}

class Local final : public Source {
    nx::ModelSource file_;
    input::File reader_;
public:
    explicit Local(nx::ModelSource file) noexcept : file_(std::move(file)), reader_(file_) {}
    Local(const Local&) = delete;
    Local& operator=(const Local&) = delete;
    Local(Local&&) = delete;
    Local& operator=(Local&&) = delete;
    ~Local() = default;
    Count extent() const noexcept override { return reader_.extent(); }
    Cause verify() const noexcept override { return reader_.verify(); }
    Cause read(Count offset, std::span<std::byte> out) noexcept override {
        return reader_.read(offset,out);
    }
};

// The accounting lock guards counters only; no allocation, I/O, ledger or user code.
class Gate final {
    std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
public:
    void lock() noexcept {
        while (busy_.test_and_set(std::memory_order_acquire))
            busy_.wait(true,std::memory_order_relaxed);
    }
    void unlock() noexcept {
        busy_.clear(std::memory_order_release);
        busy_.notify_one();
    }
};
class Pool final {
    Gate gate_;
    Stats stats_{};
public:
    const Options limits;
    explicit Pool(const Options& options) noexcept : limits(options) {}
    bool reserve(Count n) noexcept {
        std::lock_guard lock{gate_};
        if (stats_.slots >= limits.windows || n > limits.bytes - stats_.live) return false;
        stats_.live += n;
        ++stats_.slots;
        stats_.peak = std::max(stats_.peak,stats_.live);
        return true;
    }
    void release(Count n) noexcept {
        std::lock_guard lock{gate_};
        stats_.live -= n;
        --stats_.slots;
    }
    Stats snapshot() noexcept {
        std::lock_guard lock{gate_};
        return stats_;
    }
};
struct Slot final {
    std::shared_ptr<Pool> pool;
    Count charge{};
    explicit Slot(const std::shared_ptr<Pool>& p) noexcept : pool(p) {}
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    ~Slot() { if (charge) pool->release(charge); }
};
} // namespace

namespace detail {
struct Payload final {
    // Destroy the buffer before returning either reservation or dropping its allocator.
    Slot slot;
    nx::Lease lease;
    std::pmr::vector<std::byte> bytes;
    explicit Payload(const std::shared_ptr<Pool>& pool)
        : slot(pool), bytes(pool->limits.allocator ? pool->limits.allocator.get()
                                                  : std::pmr::new_delete_resource()) {}
    Result<void> claim(Count n) {
        if (!slot.pool->reserve(n)) return reject(E::budget_exhausted);
        slot.charge = n;
        if (const auto& host = slot.pool->limits.host) {
            auto held = host->claim({{},nx::Bytes{n},{}});
            if (!held) return reject(budget(held.error()));
            lease = std::move(*held);
        }
        bytes.resize(n);
        return {};
    }
};

struct State final {
    std::shared_ptr<Source> source;
    input::Owner index;
    std::shared_ptr<Pool> pool;
    std::mutex io;
    State(std::shared_ptr<Source> src, input::Owner cat, const Options& options)
        : source(std::move(src)), index(std::move(cat)), pool(std::make_shared<Pool>(options)) {}

    Result<void> transfer(Count at, std::span<std::byte> out, std::stop_token stop) {
        std::lock_guard lock{io};
        if (stop.stop_requested()) return reject(E::cancelled,at);
        if (const auto why = source->verify(); why != Cause::ok) return source_error(why,at);
        const auto limit = index->header().file_bytes;
        if (source->extent()!=limit) return source_error(Cause::model_source_changed,at);
        if (at>limit || out.size()>limit-at) return reject(E::invalid_range,at);
        while (!out.empty()) {
            if (stop.stop_requested()) return reject(E::cancelled,at);
            const auto chunk = out.first(std::min<std::size_t>(out.size(),64U<<10));
            const auto code = source->read(at,chunk);
            if (code!=Cause::ok) {
                const auto after = source->verify();
                return source_error(after==Cause::ok ? code : after,at);
            }
            at += chunk.size();
            out = out.subspan(chunk.size());
        }
        if (const auto why = source->verify(); why!=Cause::ok) return source_error(why,at);
        if (source->extent()!=limit) return source_error(Cause::model_source_changed,at);
        if (stop.stop_requested()) return reject(E::cancelled,at);
        return {};
    }
};
} // namespace detail

View reason(Failure f) noexcept {
    switch (f.code) {
    case E::source: return input::reason(f.cause);
    case E::invalid_limits: return "invalid_limits";
    case E::invalid_range: return "invalid_range";
    case E::store_closed: return "store_closed";
    case E::unknown_tensor: return "unknown_tensor";
    case E::window_too_large: return "window_too_large";
    case E::budget_exhausted: return "budget_exhausted";
    case E::stale_budget: return "stale_budget";
    case E::closed_budget: return "closed_budget";
    case E::cancelled: return "cancelled";
    case E::allocation_failed: return "allocation_failed";
    case E::internal_error: break;
    }
    return "internal_error";
}

Window::Window() noexcept = default;
Window::Window(std::unique_ptr<detail::Payload> p) noexcept : payload_(std::move(p)) {}
Window::~Window() = default;
Window::Window(Window&&) noexcept = default;
Window& Window::operator=(Window&&) noexcept = default;
void Window::reset() noexcept { payload_.reset(); }
std::span<const std::byte> Window::bytes() const & noexcept {
    if (!payload_) return {};
    return payload_->bytes;
}

Store::Store() noexcept = default;
Store::Store(std::shared_ptr<detail::State> p, Count limit) noexcept
    : state_(std::move(p)), window_limit_(limit) {}
Store::~Store() = default;
Store::Store(Store&&) noexcept = default;
Store& Store::operator=(Store&&) noexcept = default;
void Store::reset() noexcept { state_.reset(); }
const input::Catalog* Store::catalog() const & noexcept {
    return state_ ? state_->index.get() : nullptr;
}
Stats Store::stats() const noexcept { return state_ ? state_->pool->snapshot() : Stats{}; }
Count Store::capacity() const noexcept {
    if (!state_) return 0;
    const auto full=state_->pool->limits.bytes;
    return window_limit_ ? std::min(full,window_limit_) : full;
}
Count Store::window_slots() const noexcept { return state_ ? state_->pool->limits.windows : 0; }
Result<Store> Store::bounded_view(Count cap) const noexcept {
    if (!state_) return reject(E::store_closed);
    if (!cap || cap>capacity()) return reject(E::invalid_limits);
    return Store{state_,cap};
}

Result<Store> Store::open(View path, const Options& limits, std::stop_token stop) noexcept {
    if (!valid(limits)) return reject(E::invalid_limits);
    if (stop.stop_requested()) return reject(E::cancelled);
    try {
        auto src = nx::ModelSource::open(path);
        if (!src) return source_error(opening(src.error()));
        return attach(std::make_shared<Local>(std::move(*src)),limits,stop);
    } catch (const std::bad_alloc&) { return reject(E::allocation_failed); }
      catch (...) { return reject(E::internal_error); }
}

Result<Store> Store::attach(std::shared_ptr<Source> src, const Options& limits, std::stop_token stop) noexcept {
    if (!valid(limits)) return reject(E::invalid_limits);
    if (stop.stop_requested()) return reject(E::cancelled);
    if (!src) return source_error(Cause::model_source_closed);
    input::Options policy;
    policy.stop = stop;
    auto owner = input::scan(*src,policy);
    if (!owner) return source_error(owner.error().code,owner.error().offset);
    try {
        auto state = std::make_shared<detail::State>(std::move(src),std::move(*owner),limits);
        if (stop.stop_requested()) return reject(E::cancelled);
        return Store{std::move(state)};
    } catch (const std::bad_alloc&) { return reject(E::allocation_failed); }
      catch (...) { return reject(E::internal_error); }
}

Result<void> Store::verify(std::stop_token stop) const noexcept {
    if (!state_) return reject(E::store_closed);
    try { return state_->transfer(0,{},stop); }
    catch (...) { return reject(E::internal_error); }
}
Result<Window> Store::read(View name, Slice slice, std::stop_token stop) const noexcept {
    if (!state_) return reject(E::store_closed);
    if (stop.stop_requested()) return reject(E::cancelled);
    const auto* d = state_->index->tensor(name);
    if (!d) return reject(E::unknown_tensor);
    const auto [offset,n] = slice;
    if (!n || offset>d->bytes || n>d->bytes-offset ||
        offset>std::numeric_limits<Count>::max()-d->start) return reject(E::invalid_range);
    if (n>capacity()) return reject(E::window_too_large);
    try {
        auto result = std::make_unique<detail::Payload>(state_->pool);
        auto held = result->claim(n);
        if (!held) return std::unexpected(held.error());
        const auto read = state_->transfer(d->start+offset,result->bytes,stop);
        if (!read) return std::unexpected(read.error());
        return Window{std::move(result)};
    } catch (const std::bad_alloc&) { return reject(E::allocation_failed); }
      catch (...) { return reject(E::internal_error); }
}
} // namespace titan::weights::v1

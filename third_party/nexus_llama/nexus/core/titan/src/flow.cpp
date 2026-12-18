#include "nexus_next/flow.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace nexus::next::v1::flow {
Span Remainder::next(Range r) {
    if (!r.batch || r.first>=r.total) throw std::invalid_argument("invalid_input_span");
    auto size=std::min(r.batch,r.total-r.first);
    if (r.stride) size=std::min(size,r.stride-(r.first%r.stride));
    return {r.first,size,size==r.total-r.first};
}
Span Quotient::next(Range r) {
    if (!r.batch || r.first>=r.total) throw std::invalid_argument("invalid_input_span");
    auto end=r.first+std::min(r.batch,r.total-r.first);
    if (r.stride && r.first/r.stride!=end/r.stride) {
        // A later point within size_t is known to lie on or after that grid line.
        end=(r.first/r.stride+1U)*r.stride;
    }
    return {r.first,end-r.first,end==r.total};
}

std::size_t History::index(std::size_t ids,std::size_t batch) noexcept {
    const auto full=(ids-1)/batch;
    return full<7U ? 0U : full<31U ? 1U : 2U;
}
void History::record(std::size_t ids,std::size_t batch,std::size_t slots,const Meter& sample) noexcept {
    if (!ids || !batch || !slots || slots>capacity_limit || !sample.pack_ns ||
        !sample.compute_ns || sample.submitted!=ids) return;
    auto& band=windows_[index(ids,batch)];
    if (slots>1) {
        if (band.staged<8) ++band.staged;
        return;
    }
    band.staged=0;
    const auto fraction=static_cast<double>(sample.pack_ns)/static_cast<double>(sample.compute_ns);
    band.costly[band.cursor]=sample.pack_ns>=150000U && fraction>=0.02;
    band.cursor=static_cast<std::uint8_t>((band.cursor+1U)%band.costly.size());
}
bool History::ready(std::size_t ids,std::size_t batch) const noexcept {
    if (!ids || !batch) return false;
    const auto& band=windows_[index(ids,batch)];
    return band.staged<8 && std::all_of(band.costly.begin(),band.costly.end(),[](bool ok){return ok;});
}

namespace detail {
Span next(Splitter rule,Range range) {
    const auto s=rule(range);
    if (s.first!=range.first || !s.count || s.count>range.batch || s.count>range.total-range.first ||
        s.last!=(s.count==range.total-range.first) ||
        (range.stride && s.count>range.stride-range.first%range.stride))
        throw std::runtime_error("invalid_input_span");
    return s;
}

Plan choose(int requested,Range range,std::uint64_t room,const History& history,Splitter rule) {
    if (requested<automatic || requested>static_cast<int>(capacity_limit) || !range.batch ||
        range.first>range.total) throw std::invalid_argument("invalid_flow_policy");
    if (!requested || range.first==range.total) return {0,"bypass"};
    if (requested==1) return {1,nullptr};
    if (next(rule,range).last) return {1,"single_batch"};
    const auto slots=requested==automatic?2U:static_cast<std::size_t>(requested);
    if (range.batch>4096U/slots) return {1,"batch_guard"};
    if (room<minimum_room) return {1,"headroom_guard"};
    if (requested==automatic) {
        const auto remaining=range.total-range.first;
        if (range.stride) return {1,"checkpoint_grid"};
        if ((remaining-1)/range.batch<3U) return {1,"short_prompt"};
        if (!history.ready(remaining,range.batch)) return {1,"compute_bound_or_cold"};
    }
    return {slots,nullptr};
}

namespace {
struct State {
    std::array<Span,capacity_limit> pieces{};
    std::size_t head{},tail{},live{};
    bool stopped{},closed{};
    std::exception_ptr failure;
    Stats stats;
};

// Only the provider writes tail. Only the context thread advances head,
// *after* the consumer returns. A published cell is never modified in place.
class Channel final {
    std::mutex lock_;
    std::condition_variable event_;
    State state_{};
    Ports& ports_;
    const std::size_t slots_;

    bool reserve(std::size_t& slot) {
        std::unique_lock lock(lock_);
        if (!state_.stopped && state_.tail-state_.head==slots_) {
            ++state_.stats.blocked;
            ports_.blocked(state_.tail,state_.head);
        }
        event_.wait(lock,[this]{return state_.stopped || state_.tail-state_.head<slots_;});
        if (state_.stopped) return false;
        slot=state_.tail%slots_;
        return true;
    }
    bool publish(std::size_t slot,Span part) {
        {
            std::lock_guard lock(lock_);
            if (state_.stopped) return false;
            state_.pieces[slot]=part;
            ++state_.tail;
            state_.live+=part.count;
            auto& report=state_.stats;
            report.high_water=std::max(report.high_water,state_.tail-state_.head);
            report.live_ids_peak=std::max(report.live_ids_peak,state_.live);
        }
        event_.notify_one();
        return true;
    }
    void close(std::exception_ptr failure) {
        {
            std::lock_guard lock(lock_);
            state_.failure=failure;
            state_.closed=true;
        }
        event_.notify_one();
    }
    void send(Range range,Splitter rule) {
        try {
            std::size_t slot{};
            while (range.first<range.total && reserve(slot)) {
                const auto part=next(rule,range);
                ports_.prepare(slot,part);
                if (!publish(slot,part)) break;
                range.first+=part.count;
            }
        } catch (...) {
            close(std::current_exception());
            return;
        }
        close(nullptr);
    }
    bool receive() {
        std::unique_lock lock(lock_);
        event_.wait(lock,[this]{return state_.closed || state_.head!=state_.tail;});
        if (state_.failure) std::rethrow_exception(state_.failure);
        if (state_.head==state_.tail) return false;
        const auto slot=state_.head%slots_;
        const auto part=state_.pieces[slot];
        lock.unlock();
        ports_.consume(slot,part);
        lock.lock();
        ++state_.head;
        state_.live-=part.count;
        lock.unlock();
        event_.notify_one();
        return true;
    }
    void stop() {
        {
            std::lock_guard lock(lock_);
            state_.stopped=true;
        }
        event_.notify_all();
    }
public:
    Channel(Ports& callbacks,std::size_t depth) noexcept:ports_(callbacks),slots_(depth) {}
    Stats transfer(Range range,Splitter rule) {
        std::thread producer([this,range,rule]{send(range,rule);});
        try {
            while (receive()) {}
        } catch (...) {
            stop();
            producer.join();
            throw;
        }
        producer.join();
        state_.stats.slots=slots_;
        state_.stats.batches=state_.head;
        return state_.stats;
    }
};
}

Stats run(Range range,std::size_t slots,Splitter rule,Ports& callbacks) {
    if (!slots || slots>capacity_limit || range.first>range.total || !range.batch)
        throw std::invalid_argument("invalid_input_flow");
    if (range.first==range.total) return {};
    auto current=next(rule,range);
    if (slots>1 && !current.last) return Channel(callbacks,slots).transfer(range,rule);
    Stats report{1,0,1,0,0};
    for (;;) {
        callbacks.prepare(0,current);
        callbacks.consume(0,current);
        ++report.batches;
        report.live_ids_peak=std::max(report.live_ids_peak,current.count);
        if (current.last) break;
        range.first+=current.count;
        current=next(rule,range);
    }
    return report;
}
}
}

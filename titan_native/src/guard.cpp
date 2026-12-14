#include "nexus_next/guard.hpp"
#include <new>

namespace nexus::next::v1::guard {
namespace {
constexpr auto closed = std::numeric_limits<std::uint32_t>::max();
}

std::string_view message(Reason reason) noexcept {
    switch (reason) {
    case Reason::ok: return "";
    case Reason::deadline: return "deadline";
    case Reason::cancelled: return "cancelled";
    case Reason::cancel_channel_error: return "cancel_channel_error";
    case Reason::clock_error: return "clock_error";
    case Reason::request_guard_busy: return "request_guard_busy";
    case Reason::invalid_limits: return "invalid_limits";
    case Reason::low_host_memory: return "low_host_memory";
    case Reason::working_set_limit: return "working_set_limit";
    case Reason::low_gpu_memory: return "low_gpu_memory";
    case Reason::allocation_failed: return "allocation_failed";
    case Reason::resource_check: return "resource_check";
    }
    return "resource_check";
}

bool Elapsed::expired(Tick start, Tick now, Tick duration) noexcept {
    // Беззнаковая разность двух упорядоченных меток точна даже при смене знака.
    return duration>0 && static_cast<Count>(now)-static_cast<Count>(start)>=static_cast<Count>(duration);
}
bool Absolute::expired(Tick start, Tick now, Tick duration) noexcept {
    return duration>0 && start<=std::numeric_limits<Tick>::max()-duration && now>=start+duration;
}

// Закрытое состояние несовместимо с любым живым читателем. На пути callback нет ожидания писателя.
class Gate::Read final {
    Gate* gate_{};
public:
    explicit Read(Gate& gate) noexcept {
        auto n=gate.visitors_.load(std::memory_order_relaxed);
        while (n<closed-1U) {
            if (gate.visitors_.compare_exchange_weak(n,n+1U,std::memory_order_acquire,
                                                    std::memory_order_relaxed)) {
                gate_=&gate;
                break;
            }
        }
    }
    ~Read() {
        if (gate_) gate_->visitors_.fetch_sub(1U,std::memory_order_release);
    }
    Read(const Read&)=delete;
    Read& operator=(const Read&)=delete;
    Read(Read&&)=delete;
    Read& operator=(Read&&)=delete;
    explicit operator bool() const noexcept {return gate_!=nullptr;}
};

Reason Gate::begin(int timeout_ms) noexcept {
    if (timeout_ms<0 || timeout_ms>max_timeout_ms) return Reason::invalid_limits;
    std::uint32_t expected=0;
    if (!visitors_.compare_exchange_strong(expected,closed,std::memory_order_acquire))
        return Reason::request_guard_busy;
    Tick start=first_tick;
    if (timeout_ms) {
        try {start=ports_.probe.now();}
        catch (...) {
            visitors_.store(0,std::memory_order_release);
            return Reason::clock_error;
        }
    }
    epoch_.start=start;
    epoch_.duration=ns_per_ms*timeout_ms;
    epoch_.seen.store(start,std::memory_order_relaxed);
    epoch_.next_ms.store(first_tick,std::memory_order_relaxed);
    epoch_.reason.store(Reason::ok,std::memory_order_relaxed);
    visitors_.store(0,std::memory_order_release);
    return Reason::ok;
}

Reason Gate::publish(Reason reason) noexcept {
    if (reason==Reason::ok) return epoch_.reason.load();
    auto expected=Reason::ok;
    return epoch_.reason.compare_exchange_strong(expected,reason)?reason:expected;
}

Reason Gate::control() noexcept {
    if (const auto prior=epoch_.reason.load(); prior!=Reason::ok) return prior;
    // Сравниваем только с измерением, завершившимся до этого чтения часов.
    auto seen=epoch_.seen.load();
    Tick now{};
    try {now=ports_.probe.now();}
    catch (...) {return publish(Reason::clock_error);}
    if (now<seen) return publish(Reason::clock_error);
    while (now>seen && !epoch_.seen.compare_exchange_weak(seen,now)) {}
    const bool due=ports_.expired(epoch_.start,now,epoch_.duration);
    if (ports_.has_marker) {
        const auto ms=now/ns_per_ms;
        auto next=epoch_.next_ms.load();
        // ms <= INT64_MAX/1'000'000; ms+10 представимо для любой допустимой метки.
        if (ms>=next && epoch_.next_ms.compare_exchange_strong(next,ms+10)) {
            try {
                switch (ports_.probe.marker()) {
                case Marker::absent: break;
                case Marker::present: return publish(Reason::cancelled);
                default: return publish(Reason::cancel_channel_error);
                }
            } catch (...) {return publish(Reason::cancel_channel_error);}
        }
    }
    return publish(due ? Reason::deadline : Reason::ok);
}

Reason Gate::cancel() noexcept {
    const Read lease{*this};
    return lease ? publish(Reason::cancelled) : Reason::request_guard_busy;
}
Reason Gate::poll() noexcept {
    const Read lease{*this};
    return lease ? control() : Reason::request_guard_busy;
}
Reason Gate::check(Thresholds t) noexcept {
    const Read lease{*this};
    if (!lease) return Reason::request_guard_busy;
    if (const auto prior=control(); prior!=Reason::ok) return prior;
    try {
        if (t.reserve.count() || t.working.count()) {
            const auto h=ports_.probe.host();
            const auto result=check_host({h.available,t.reserve,h.rss,t.working});
            if (!result) return publish(result.error()==BudgetError::low_host_memory ?
                                        Reason::low_host_memory : Reason::working_set_limit);
        }
        if (t.device && t.gpu.count() && ports_.probe.gpu_free()<t.gpu)
            return publish(Reason::low_gpu_memory);
    } catch (const std::bad_alloc&) {return publish(Reason::allocation_failed);}
      catch (...) {return publish(Reason::resource_check);}
    return publish(Reason::ok);
}
} // namespace nexus::next::v1::guard

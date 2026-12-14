#pragma once

#include "nexus_next/budget.hpp"
#include <atomic>
#include <concepts>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

namespace nexus::next::v1::guard {
using Tick = std::int64_t; // Монотонные наносекунды, эпоха произвольная.
inline constexpr Tick ns_per_ms = 1'000'000;
inline constexpr int max_timeout_ms = 86'400'000;
inline constexpr Tick first_tick = std::numeric_limits<Tick>::min();

enum class Reason : std::uint8_t {
    ok, deadline, cancelled, cancel_channel_error, clock_error, request_guard_busy,
    invalid_limits, low_host_memory, working_set_limit, low_gpu_memory, allocation_failed, resource_check
};
[[nodiscard]] std::string_view message(Reason) noexcept;

enum class Marker : std::uint8_t { absent, present, failed };
struct Thresholds final {
    Bytes reserve{}, working{}, gpu{};
    bool device{};
};
struct Host final { Bytes available{}, rss{}; };

/// Невладеющая граница: экземпляр должен пережить все poll/check и быть потокобезопасным.
struct ProbeV1 {
    static constexpr int version = 1;
    [[nodiscard]] virtual Tick now() = 0;
    [[nodiscard]] virtual Marker marker() = 0;
    [[nodiscard]] virtual Host host() = 0;
    [[nodiscard]] virtual Bytes gpu_free() = 0;
protected:
    ~ProbeV1() = default;
};

using Deadline = bool (*)(Tick,Tick,Tick) noexcept;
/// Срок в нс ∈ [0,86'400'000'000'000], now >= start. Нулевой срок не ограничивает.
template<class T>
concept ClockV1 = requires {
    requires T::version == 1;
    requires std::same_as<decltype(&T::expired),Deadline>;
};
struct Elapsed final {
    static constexpr int version = 1;
    [[nodiscard]] static bool expired(Tick start, Tick now, Tick duration) noexcept;
};
struct Absolute final {
    static constexpr int version = 1;
    [[nodiscard]] static bool expired(Tick start, Tick now, Tick duration) noexcept;
};

/// Один обслуживаемый контекст. Смену владельца или политики выполнять между сеансами.
class Gate final {
    struct Epoch final {
        Tick start{first_tick}, duration{};
        std::atomic<Tick> seen{first_tick}, next_ms{first_tick};
        std::atomic<Reason> reason{Reason::ok};
    };
    struct Ports final {ProbeV1& probe; Deadline expired; bool has_marker;};
    Ports ports_;
    Epoch epoch_;
    std::atomic<std::uint32_t> visitors_{};

    class Read;
    [[nodiscard]] Reason publish(Reason) noexcept;
    [[nodiscard]] Reason control() noexcept;
public:
    static constexpr int version = 1;
    template<ClockV1 Clock>
    explicit Gate(std::in_place_type_t<Clock>, ProbeV1& source, bool has_marker) noexcept
        :ports_{source,&Clock::expired,has_marker} {}
    ~Gate() = default;
    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;
    Gate(Gate&&) = delete;
    Gate& operator=(Gate&&) = delete;
    /// Только владелец, когда все старые callback завершены; ошибка сохраняет предыдущий запрос.
    [[nodiscard]] Reason begin(int timeout_ms) noexcept;
    [[nodiscard]] Reason cancel() noexcept;
    [[nodiscard]] Reason poll() noexcept;
    [[nodiscard]] Reason check(Thresholds thresholds) noexcept;
};
} // namespace nexus::next::v1::guard

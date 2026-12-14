#pragma once

#include "nexus_next/scalar.hpp"
#include <bit>
#include <compare>
#include <limits>
#include <type_traits>

namespace nexus::next::v1 {
namespace detail {
template<class Tag>
class Amount final {
    Count value_{};
public:
    constexpr Amount() noexcept = default;
    template<std::same_as<Count> T>
    explicit constexpr Amount(T count) noexcept : value_(count) {}
    [[nodiscard]] constexpr Count count() const noexcept { return value_; }
    constexpr auto operator<=>(const Amount&) const noexcept = default;
};
struct ByteTag;
struct MiBTag;
} // namespace detail

using Bytes = detail::Amount<detail::ByteTag>;
using MiB = detail::Amount<detail::MiBTag>;
inline constexpr Count units_per_mib = Count{1} << 20;

enum class BudgetError : std::uint8_t {
    overflow, invalid_alignment, gpu_admission, low_host_memory, working_set_limit,
    allocation_failed, closed, inactive, invalid_request, untrusted_sample, stale_sample, exhausted
};
template<class T> using BudgetResult = std::expected<T, BudgetError>;

[[nodiscard]] constexpr BudgetResult<Bytes> to_bytes(MiB size) noexcept {
    if (size.count() > std::numeric_limits<Count>::max() / units_per_mib)
        return std::unexpected(BudgetError::overflow);
    return Bytes{size.count() * units_per_mib};
}
[[nodiscard]] constexpr MiB floor_mib(Bytes size) noexcept {
    return MiB{size.count() / units_per_mib};
}

template<AddV1 Kernel>
[[nodiscard]] constexpr BudgetResult<Bytes> align_up(Bytes size, Bytes page) noexcept {
    if (!std::has_single_bit(page.count())) return std::unexpected(BudgetError::invalid_alignment);
    const auto remainder = size.count() & (page.count() - 1);
    if (!remainder) return size;
    const auto rounded = Kernel::add_count(size.count(), page.count() - remainder);
    if (!rounded) return std::unexpected(BudgetError::overflow);
    return Bytes{*rounded};
}

struct HostMemory final {
    Bytes available, reserve, rss, working;
};
struct GpuRequest final {
    MiB requested, reserve, scratch, experts;
};
struct GpuBudget final {
    MiB actual, weights;
    constexpr bool operator==(const GpuBudget&) const noexcept = default;
};

/// Контракт вычисления бюджета, независимо от происхождения показаний.
template<class T>
concept CapV1 = requires {
    requires T::version == 1;
    requires std::same_as<decltype(&T::cap), MiB (*)(MiB, MiB, MiB, MiB) noexcept>;
    requires std::same_as<decltype(&T::host), Bytes (*)(HostMemory) noexcept>;
};

template<CapV1 Policy>
[[nodiscard]] constexpr BudgetResult<GpuBudget> admit_gpu(GpuRequest req, Bytes free) noexcept {
    const auto cap = Policy::cap(req.requested, floor_mib(free), req.reserve, req.scratch);
    if (cap <= req.experts) return std::unexpected(BudgetError::gpu_admission);
    return GpuBudget{cap, MiB{cap.count() - req.experts.count()}};
}

template<CapV1 Policy>
[[nodiscard]] constexpr Bytes host_room(HostMemory h) noexcept {
    return Policy::host(h);
}

/// Равенство допустимо при работе, хотя нового объёма уже не выдаём.
[[nodiscard]] constexpr BudgetResult<void> check_host(HostMemory h) noexcept {
    if (h.available < h.reserve) return std::unexpected(BudgetError::low_host_memory);
    if (h.working.count() && (!h.rss.count() || h.rss > h.working))
        return std::unexpected(BudgetError::working_set_limit);
    return {};
}
} // namespace nexus::next::v1

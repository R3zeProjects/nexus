#pragma once
#include "nexus_next/context.hpp"

namespace nexus::next::v1 {
struct CapacityMask final {
    static constexpr int version=1;
    [[nodiscard]] static constexpr std::uint32_t round(std::uint32_t n) noexcept {
        return n && n<=1048576U ? (n+255U)&~255U : 0U;
    }
};
static_assert(CapacityV1<CapacityMask>);
} // namespace nexus::next::v1

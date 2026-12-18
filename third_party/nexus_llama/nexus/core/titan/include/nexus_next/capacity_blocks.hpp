#pragma once
#include "nexus_next/context.hpp"

namespace nexus::next::v1 {
struct CapacityBlocks final {
    static constexpr int version=1;
    [[nodiscard]] static constexpr std::uint32_t round(std::uint32_t n) noexcept {
        if (!n || n>1048576U) return 0;
        return ((n-1U)/256U+1U)*256U;
    }
};
static_assert(CapacityV1<CapacityBlocks>);
} // namespace nexus::next::v1

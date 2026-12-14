#pragma once
#include "nexus_next/execution.hpp"
namespace nexus::next::v1 {
struct RowsThreshold final {
    static constexpr int version = 1;
    [[nodiscard]] static Count count(std::span<const Signed> rows, int threads) noexcept {
        if (threads < 1 || threads > 512) return 0;
        const Signed bound=static_cast<Signed>(threads)*16;
        Count found{};
        for (Signed n : rows) if (n >= bound) ++found;
        return found;
    }
};
static_assert(RowCountV1<RowsThreshold> && ExecutionV1<Planner<RowsThreshold>>);
} // namespace nexus::next::v1

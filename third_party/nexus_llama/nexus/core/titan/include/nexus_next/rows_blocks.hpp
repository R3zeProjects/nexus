#pragma once
#include "nexus_next/execution.hpp"
namespace nexus::next::v1 {
struct RowsBlocks final {
    static constexpr int version = 1;
    [[nodiscard]] static Count count(std::span<const Signed> rows, int threads) noexcept {
        if (threads < 1 || threads > 512) return 0;
        Count found{};
        for (Signed n : rows) if (n / 16 >= threads) ++found;
        return found;
    }
};
static_assert(RowCountV1<RowsBlocks> && ExecutionV1<Planner<RowsBlocks>>);
} // namespace nexus::next::v1

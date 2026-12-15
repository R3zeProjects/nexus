#pragma once

// Standalone benchmark interface. No runtime entry point.
#include "titan/q4.hpp"

namespace rowlane {
namespace num=titan::numeric::v1;
using num::Count;
enum class Route { scalar, rows4 };
struct Policy final { Route route=Route::rows4; bool permit_sse2=true; };
struct Trace final {
    Count window_requests{},simd_rows{},scalar_blocks{},replayed_tiles{},scratch_high{};
    bool lane_eligible{};
};
[[nodiscard]] Count packed_tile_bytes() noexcept;
[[nodiscard]] bool sse2_available() noexcept;
[[nodiscard]] num::Result<num::Vector> matvec(const num::wt::Store&,num::View,
    std::span<const float>,Policy={},num::Options={},std::stop_token={},Trace* =nullptr) noexcept;
} // namespace rowlane

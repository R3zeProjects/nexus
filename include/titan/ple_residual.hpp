#pragma once
#include "titan/numeric.hpp"

namespace titan::ple::v1 {
inline constexpr std::size_t residual_values=4*2048;
using ResidualResult=std::expected<numeric::v1::Vector,std::string_view>;
/// One position, four contiguous streams. All three inputs have 8192 finite floats
/// in the same coordinate order. Returns hidden + (gated + activated) in binary32.
/// No file, state update, fallback, broadcasting or in-place aliasing.
[[nodiscard]] ResidualResult residual(std::span<const float> hidden,std::span<const float> gated,
                                     std::span<const float> activated,std::stop_token = {}) noexcept;
} // namespace titan::ple::v1

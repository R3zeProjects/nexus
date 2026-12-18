#pragma once

#include "titan/qwen4_hc_init.hpp"

#include <expected>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

namespace titan::qwen4::hc::v1 {
inline constexpr Count combine_input_values = hidden_values + width + streams;

struct Combined final {
    std::vector<float> hidden;  // F32: [stream][feature]
};
using CombineResult = std::expected<Combined, std::string_view>;

/// Qwen4Exp HC scatter-combine: out[s,i] = residual[s,i] + block_out[i] * (2 * sigmoid(inject[s])).
/// Matches Hero v0.7.4 ggml_sigmoid -> ggml_scale(2.0f) -> ggml_mul -> ggml_add bitwise.
[[nodiscard]] CombineResult combine(
    std::span<const float> residual,
    std::span<const float> block_out,
    std::span<const float> inject,
    std::stop_token = {}) noexcept;
} // namespace titan::qwen4::hc::v1

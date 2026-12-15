#pragma once

#include "titan/qwen4_hc_init.hpp"

#include <expected>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

namespace titan::qwen4::hc::v1 {
inline constexpr Count prenorm_bytes = hidden_values * 4;

struct Prenormed final {
    std::vector<float> normalized;  // F32: [stream][feature], layer 0 attention prenorm
    Count payload_bytes{}, windows{};
};
using PrenormResult = std::expected<Prenormed, std::string_view>;

/// Layer 0 HC attention pre-normalization: per-stream RMSNorm (eps=1e-6) then MUL by
/// blk.0.hc_attn_norm.weight (F32 [8192]). Exact Hero v0.7.4 scalar F32 arithmetic.
/// Does not run HC projections, attention, KV cache, or full layer execution.
[[nodiscard]] PrenormResult attn_prenorm(
    const wt::Store&,
    std::span<const float> hidden,
    Count weight_limit = prenorm_bytes,
    std::stop_token = {}) noexcept;
} // namespace titan::qwen4::hc::v1

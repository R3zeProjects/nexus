#pragma once

#include "titan/weights.hpp"

#include <cstdint>
#include <expected>
#include <stop_token>
#include <string_view>
#include <vector>

namespace titan::qwen4::hc::v1 {
namespace wt=titan::weights::v1;
using Id=std::uint32_t;
using Count=wt::Count;

inline constexpr Count width=2048, streams=4, hidden_values=streams*width;
inline constexpr Count block_bytes=176, embedding_bytes=8*block_bytes;

struct Initialized final {
    std::vector<float> hidden;  // F32: [stream][feature], for this position before layer 0
    Count payload_bytes{}, windows{};
};
using Result=std::expected<Initialized,std::string_view>;

/// One explicit token ID in the plain Q5_K Qwen4Exp profile. No text processing.
/// Reads only the corresponding token_embd.weight row; no adapters or transforms.
[[nodiscard]] Result initialize(const wt::Store&,Id token,Count weight_limit=embedding_bytes,
                                std::stop_token = {}) noexcept;
} // namespace titan::qwen4::hc::v1

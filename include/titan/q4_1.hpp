#pragma once

#include "titan/q4.hpp"

namespace titan::numeric::v1::q4_1 {
inline constexpr Count bytes=20,values=32;
using Method=q4::Method;
using Block=q4::Block;

/// GGUF Q4_1: two binary16 fields (step, minimum), then 16 pairs of
/// unsigned four-bit codes. The block layout, unlike Q4_0, has a bias.
[[nodiscard]] Result<Block> decode(std::span<const std::byte>,
                                    Method = Method::paired,
                                    std::stop_token = {}) noexcept;
} // namespace titan::numeric::v1::q4_1

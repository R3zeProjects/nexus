#pragma once

#include "titan/q4.hpp"

namespace titan::numeric::v1::q4_k {
using Method=q4::Method;
using Block=q4::Block;
inline constexpr Count bytes=144,segments=8,values=segments*q4::values;

/// Decode one 32-value segment from a complete Q4_K superblock.
/// The caller need not allocate 256 decoded weights at once.
[[nodiscard]] Result<Block> decode(std::span<const std::byte>,Count segment,
                                    Method = Method::paired,
                                    std::stop_token = {}) noexcept;
} // namespace titan::numeric::v1::q4_k

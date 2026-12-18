#pragma once

#include "titan/q4.hpp"

namespace titan::numeric::v1::q5_1 {
inline constexpr Count bytes=24,values=32;
using Method=q4::Method;
using Block=q4::Block;

/// Q5_1: little-endian half step and offset, 32 upper bits, 16 nibble pairs.
/// Codes are unsigned; unlike Q5_0 there is no fixed subtraction.
[[nodiscard]] Result<Block> decode(std::span<const std::byte>,
                                    Method = Method::paired,
                                    std::stop_token = {}) noexcept;
} // namespace titan::numeric::v1::q5_1

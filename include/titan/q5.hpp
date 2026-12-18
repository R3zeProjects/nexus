#pragma once

#include "titan/q4.hpp"

namespace titan::numeric::v1::q5 {
inline constexpr Count bytes=22,values=32;
using Method=q4::Method;
using Block=q4::Block;

/// One little-endian Q5_0 block: signed half scale, 32 upper bits, 16 pairs
/// of low nibbles. No padding. Both strategies accept unaligned bytes.
[[nodiscard]] Result<Block> decode(std::span<const std::byte>,
                                    Method = Method::paired,
                                    std::stop_token = {}) noexcept;
} // namespace titan::numeric::v1::q5

#pragma once

#include "titan/numeric.hpp"

#include <array>

namespace titan::numeric::v1::q4 {
inline constexpr Count bytes=18,values=32;
using Block=std::array<float,values>;

/// One complete GGUF Q4_0 block, including its little-endian binary16 scale.
/// Independent of alignment. Does not accept partial or padded blocks.
[[nodiscard]] Result<Block> decode(std::span<const std::byte>,
                                    Method = Method::paired,
                                    std::stop_token = {}) noexcept;
} // namespace titan::numeric::v1::q4

#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace titan::weights::v1::detail {
inline constexpr auto table = [] {
    std::array<std::uint32_t,256> values{};
    for (std::uint32_t i=0;i<values.size();++i) {
        std::uint32_t r=i;
        for (int j=0;j<8;++j) r = (r >> 1) ^ ((r & 1U) ? 0xedb88320U : 0U);
        values[i]=r;
    }
    return values;
}();

/// Append bytes to the uncomplemented IEEE CRC-32 state.
inline std::uint32_t update(std::uint32_t crc,std::span<const std::byte> bytes) noexcept {
    for (auto b:bytes) crc=(crc >> 8) ^ table[(crc ^ std::to_integer<unsigned>(b)) & 0xffU];
    return crc;
}
} // namespace titan::weights::v1::detail

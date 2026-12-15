#pragma once

#include "titan/q5.hpp"

namespace titan::numeric::v1::q5::detail {
// Shared on-disk geometry only. Callers validate the header and method before
// passing the fixed size tail. Conversion receives an unsigned code in [0,31].
template<class Convert>
[[nodiscard]] Result<Block> unpack(std::span<const std::byte,20> tail,Method method,
                                   Convert convert) noexcept {
    const auto plane=tail.first<4>();
    const auto pairs=tail.last<16>();
    Result<Block> result(std::in_place);
    if (method==Method::paired) {
        Word upper=0;
        for (std::size_t b=0;b<plane.size();++b)
            upper|=std::to_integer<Word>(plane[b])<<(8*b);
        for (std::size_t j=0;j<values/2;++j) {
            const auto pair=std::to_integer<int>(pairs[j]);
            const auto k=j+values/2;
            const int low=(pair&15)+int((upper>>j)&1U)*16;
            const int high=(pair>>4)+int((upper>>k)&1U)*16;
            (*result)[j]=convert(low);
            (*result)[k]=convert(high);
        }
    } else {
        // Read one upper bit per lane instead of reconstructing a little-endian word.
        for (std::size_t i=0;i<values;++i) {
            const bool top=(std::to_integer<unsigned>(plane[i/8])&(1U<<(i%8)))!=0;
            const int pair=std::to_integer<int>(pairs[i%(values/2)]);
            const int nibble=i<values/2 ? pair%16 : pair/16;
            (*result)[i]=convert(top ? 16+nibble : nibble);
        }
    }
    return result;
}
} // namespace titan::numeric::v1::q5::detail

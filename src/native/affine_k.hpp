#pragma once

#include "titan/q4.hpp"

namespace titan::numeric::v1::affine_k {
using Block=q4::Block;
using Method=q4::Method;
using Bytes=std::span<const std::byte>;
struct Factors final { Word scale,bias; };

inline Word byte(Bytes data,Count at) noexcept {
    return std::to_integer<Word>(data[at]);
}
inline Factors paired(Bytes fields,Count g) noexcept {
    if (g<4) return {byte(fields,g)&63U,byte(fields,g+4)&63U};
    const auto low=byte(fields,g+4);
    return {(low&15U)|((byte(fields,g-4)>>6)<<4),
            (low>>4)|((byte(fields,g)>>6)<<4)};
}

// Alternative interpretation by bit position. For high groups the low four
// bits are consecutive; the high two are stored above an earlier factor.
inline Word coefficient(Bytes fields,Count group,Count plane) noexcept {
    const Count lane=group%4;
    const Count head=(lane+4*plane)*8;
    Word value=0;
    for (Word b=0;b<6;++b) {
        const auto bit=group<4 ? head+b :
            (b<4 ? 64+8*lane+4*plane+b : head+b+2);
        value|=((byte(fields,bit/8)>>(bit%8))&1U)<<b;
    }
    return value;
}

// The 4-bit and 5-bit affine formats differ only by a 32-byte high plane.
// Entry points select their fixed geometry at compile time, never by probing bytes.
template<unsigned Bits>
Result<Block> decode(Bytes raw,Count g,Method method,std::stop_token stop) noexcept {
    static_assert(Bits==4 || Bits==5);
    constexpr Count low=Bits==5 ? 48 : 16;
    constexpr Count bytes=low+128,segments=8;
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::paired && method!=Method::linear)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    if (g>=segments) return std::unexpected(Failure{Error::invalid_row});
    const auto step=numeric::v1::decode(1,raw.first(2));
    if (!step) return std::unexpected(step.error());
    const auto offset=numeric::v1::decode(1,raw.subspan(2,2));
    if (!offset) return std::unexpected(offset.error());

    const auto fields=raw.subspan(4,12);
    const auto [s,m]=method==Method::paired ? paired(fields,g) :
        Factors{coefficient(fields,g,0),coefficient(fields,g,1)};
    const float d=*step*float(s), bias=*offset*float(m);
    const auto data=raw.subspan(low+(g/2)*32,32);
    Block out{};
    for (Count i=0;i<out.size();++i) {
        Word code{};
        if (method==Method::paired) {
            code=(byte(data,i)>>((g%2)*4))&15U;
            if constexpr (Bits==5) code|=((byte(raw,16+i)>>g)&1U)<<4;
        } else {
            const Count pos=32*g+i;
            const auto packed=byte(raw,low+(pos/64)*32+pos%32);
            code=(pos%64)<32 ? packed%16 : packed/16;
            if constexpr (Bits==5) {
                const Word flags=byte(raw,16+pos%32);
                code+=16*((flags/(1U<<(pos/32)))%2);
            }
        }
        // The two products are exact in binary32; subtraction rounds once.
        out[i]=d*float(code)-bias;
    }
    return out;
}
} // namespace titan::numeric::v1::affine_k

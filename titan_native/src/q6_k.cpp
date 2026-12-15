#include "titan/q6_k.hpp"

namespace titan::numeric::v1::q6_k {
namespace {
using Bytes=std::span<const std::byte>;
Word byte(Bytes data,Count offset) noexcept {
    return std::to_integer<Word>(data[offset]);
}
int signed_scale(Word value) noexcept {
    return value<128 ? int(value) : int(value)-256;
}

// A logical segment reads one nibble and one bit pair per byte from two
// contiguous planes. Each half-segment has its own signed 8-bit factor.
void paired(Block& out,Bytes raw,Count g,float d) noexcept {
    const auto low=raw.subspan((g/4)*64+(g%2)*32,32);
    const auto high=raw.subspan(128+(g/4)*32,32);
    const auto lo_shift=(g%4/2)*4, hi_shift=(g%4)*2;
    for (Count part=0;part<2;++part) {
        const float factor=d*float(signed_scale(byte(raw,192+2*g+part)));
        for (Count j=part*16;j<(part+1)*16;++j) {
            const auto lo=(byte(low,j)>>lo_shift)&15U;
            const auto hi=(byte(high,j)>>hi_shift)&3U;
            out[j]=factor*float(int(lo|(hi<<4))-32);
        }
    }
}

// Alternate path: derive byte and bit positions from a logical column.
void linear(Block& out,Bytes raw,Count g,float d) noexcept {
    for (Count j=0;j<out.size();++j) {
        const auto column=32*g+j;
        const auto nibble=byte(raw,(column/128)*64+column%64);
        const auto plane=byte(raw,128+(column/128)*32+column%32);
        const auto lo=(column&64U) ? nibble/16U : nibble%16U;
        const auto hi=(plane>>(column/32%4*2))%4U;
        const int scale=int((byte(raw,192+column/16)+128U)%256U)-128;
        out[j]=(d*float(scale))*float(int(lo+16U*hi)-32);
    }
}
} // namespace

Result<Block> decode(Bytes raw,Count g,Method method,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::paired && method!=Method::linear)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    if (g>=segments) return std::unexpected(Failure{Error::invalid_row});
    const auto d=numeric::v1::decode(1,raw.last(2));
    if (!d) return std::unexpected(d.error());
    Block out{};
    (method==Method::paired ? paired : linear)(out,raw,g,*d);
    return out;
}
} // namespace titan::numeric::v1::q6_k

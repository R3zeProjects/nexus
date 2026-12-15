#include "titan/q4_k.hpp"

namespace titan::numeric::v1::q4_k {
namespace {
using Bytes=std::span<const std::byte>;
struct Factors final { Word scale,bias; };

Word byte(Bytes data,Count at) noexcept {
    return std::to_integer<Word>(data[at]);
}
Factors paired(Bytes fields,Count g) noexcept {
    if (g<4) return {byte(fields,g)&63U,byte(fields,g+4)&63U};
    const auto low=byte(fields,g+4);
    return {(low&15U)|((byte(fields,g-4)>>6)<<4),
            (low>>4)|((byte(fields,g)>>6)<<4)};
}

// Alternative interpretation by bit position. For high groups the low four
// bits are consecutive; the high two are stored above an earlier factor.
Word coefficient(Bytes fields,Count group,Count plane) noexcept {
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
} // namespace

Result<Block> decode(Bytes raw,Count g,Method method,std::stop_token stop) noexcept {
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
    const auto data=raw.subspan(16+(g/2)*32,32);
    Block out{};
    for (Count i=0;i<out.size();++i) {
        const auto pair=byte(data,i);
        const auto code=method==Method::paired ? ((pair>>((g%2)*4))&15U) :
            (g%2 ? pair/16 : pair%16);
        // The two products are exact in binary32; subtraction rounds once.
        out[i]=d*float(code)-bias;
    }
    return out;
}
} // namespace titan::numeric::v1::q4_k

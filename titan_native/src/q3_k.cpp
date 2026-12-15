#include "titan/q3_k.hpp"

namespace titan::numeric::v1::q3_k {
namespace {
using Bytes=std::span<const std::byte>;
Word byte(Bytes data,Count offset) noexcept {
    return std::to_integer<Word>(data[offset]);
}
int factor(Bytes raw,Count half) noexcept {
    const Word low=(byte(raw,96+half%8)>>(4*(half/8)))&15U;
    const Word high=(byte(raw,104+half%4)>>(2*(half/4)))&3U;
    return int(low|(high<<4))-32;
}

// One low plane covers four successive segments. Each bit of the high
// mask controls one entire segment's lane, with a set bit meaning >= 0.
void paired(Block& out,Bytes raw,Count g,float d) noexcept {
    const auto pairs=raw.subspan(32+(g/4)*32,32);
    const auto shift=(g%4)*2;
    for (Count part=0;part<2;++part) {
        const float scale=d*float(factor(raw,2*g+part));
        for (Count j=part*16;j<(part+1)*16;++j) {
            const int low=int((byte(pairs,j)>>shift)&3U);
            const bool nonnegative=(byte(raw,j)&(1U<<g))!=0;
            out[j]=scale*float(nonnegative ? low : low-4);
        }
    }
}

// Decode each original logical column separately. The four low and two
// high bits of its scale live in different planes.
void linear(Block& out,Bytes raw,Count g,float d) noexcept {
    const auto fields=raw.subspan(96,12);
    for (Count j=0;j<out.size();++j) {
        const auto column=32*g+j, h=column/16;
        int scale=-32;
        for (Word b=0;b<6;++b) {
            const auto bit=b<4 ? 8*(h%8)+4*(h/8)+b :
                                  64+8*(h%4)+2*(h/4)+b-4;
            if (byte(fields,bit/8)&(1U<<(bit%8))) scale+=1<<b;
        }
        const auto lane=column%32;
        const auto pairs=byte(raw,32+(column/128)*32+lane);
        const Word low=(pairs/(1U<<((column/32%4)*2)))%4;
        const Word upper=(byte(raw,lane)/(1U<<(column/32)))%2;
        out[j]=(d*float(scale))*float(int(low+4*upper)-4);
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
} // namespace titan::numeric::v1::q3_k

#include "titan/q2_k.hpp"

namespace titan::numeric::v1::q2_k {
namespace {
using Bytes=std::span<const std::byte>;
Word byte(Bytes data,Count offset) noexcept {
    return std::to_integer<Word>(data[offset]);
}
struct Parameters {
    float d;
    float minimum;
};

// One packed byte contains a pair of bits for each of four consecutive
// 32-weight segments. The 16-weight halves have separate affine parameters.
void paired(Block& out,Bytes raw,Count group,Parameters p) noexcept {
    const auto fields=raw.subspan(16+32*(group/4),32);
    const auto shift=2*(group%4);
    for (Count part=0;part<2;++part) {
        const auto control=byte(raw,2*group+part);
        const float scale=p.d*float(control&15U);
        const float offset=p.minimum*float(control>>4);
        for (Count j=part*16;j<(part+1)*16;++j) {
            const auto symbol=(byte(fields,j)>>shift)&3U;
            out[j]=scale*float(symbol)-offset;
        }
    }
}

// Address by original logical column. Treat a packed byte as four base-4
// digits; this path does not share the paired method's bit masks.
void linear(Block& out,Bytes raw,Count group,Parameters p) noexcept {
    constexpr Word place[]{1,4,16,64};
    for (Count j=0;j<out.size();++j) {
        const auto column=32*group+j;
        const auto control=byte(raw,column/16);
        const auto tile=column/128;
        const auto within=column-tile*128;
        const auto packed=byte(raw,16+32*tile+within%32);
        const auto symbol=(packed/place[within/32])%4;
        const auto scaled=(p.d*float(control%16))*float(symbol);
        out[j]=scaled-p.minimum*float(control/16);
    }
}
} // namespace

Result<Block> decode(Bytes raw,Count g,Method method,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::paired && method!=Method::linear)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    if (g>=segments) return std::unexpected(Failure{Error::invalid_row});
    const auto d=numeric::v1::decode(1,raw.subspan(80,2));
    if (!d) return std::unexpected(d.error());
    const auto minimum=numeric::v1::decode(1,raw.last(2));
    if (!minimum) return std::unexpected(minimum.error());
    Block out{};
    (method==Method::paired ? paired : linear)(out,raw,g,{*d,*minimum});
    return out;
}
} // namespace titan::numeric::v1::q2_k

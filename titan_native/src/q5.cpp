#include "titan/q5.hpp"

namespace titan::numeric::v1::q5 {
Result<Block> decode(std::span<const std::byte> raw,Method method,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::paired && method!=Method::linear)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    const auto scale=numeric::v1::decode(1,raw.first(2));
    if (!scale) return std::unexpected(scale.error());

    const auto plane=raw.subspan<2,4>();
    const auto pairs=raw.subspan(6);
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
            (*result)[j]=float(low-16)*(*scale);
            (*result)[k]=float(high-16)*(*scale);
        }
    } else {
        // Read the upper bit independently; when clear the signed range is [-16,-1].
        for (std::size_t i=0;i<values;++i) {
            const bool nonnegative=(std::to_integer<unsigned>(plane[i/8])&(1U<<(i%8)))!=0;
            const int pair=std::to_integer<int>(pairs[i%(values/2)]);
            const int nibble=i<values/2 ? pair%16 : pair/16;
            (*result)[i]=float(nonnegative ? nibble : nibble-16)*(*scale);
        }
    }
    return result;
}
} // namespace titan::numeric::v1::q5

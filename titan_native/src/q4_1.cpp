#include "titan/q4_1.hpp"

namespace titan::numeric::v1::q4_1 {
Result<Block> decode(std::span<const std::byte> raw,Method method,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::paired && method!=Method::linear)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    const auto step=numeric::v1::decode(1,raw.first(2));
    if (!step) return std::unexpected(step.error());
    const auto offset=numeric::v1::decode(1,raw.subspan(2,2));
    if (!offset) return std::unexpected(offset.error());

    const auto pairs=raw.subspan(4);
    Result<Block> result(std::in_place);
    // A 4-bit integer times a finite binary16 step is exact in binary32.
    // The sum, in contrast, may require rounding.
    if (method==Method::paired) {
        for (std::size_t j=0;j<values/2;++j) {
            const auto pair=std::to_integer<unsigned>(pairs[j]);
            (*result)[j]=float(pair&15U)*(*step)+(*offset);
            (*result)[j+values/2]=float(pair>>4U)*(*step)+(*offset);
        }
    } else {
        for (std::size_t i=0;i<values;++i) {
            const auto pair=std::to_integer<unsigned>(pairs[i%(values/2)]);
            const auto code=i<values/2 ? pair%16U : pair/16U;
            (*result)[i]=float(code)*(*step)+(*offset);
        }
    }
    return result;
}
} // namespace titan::numeric::v1::q4_1

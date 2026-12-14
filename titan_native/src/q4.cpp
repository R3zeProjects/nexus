#include "titan/q4.hpp"

namespace titan::numeric::v1::q4 {
Result<Block> decode(std::span<const std::byte> raw,Method method,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::paired && method!=Method::linear)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    const auto scale=numeric::v1::decode(1,raw.first(2));
    if (!scale) return std::unexpected(scale.error());

    Result<Block> result(std::in_place);
    const auto pairs=raw.subspan(2);
    // A byte joins columns j and j+16, not adjacent columns. Scale may be negative.
    if (method==Method::paired) {
        for (std::size_t j=0;j<values/2;++j) {
            const int pair=std::to_integer<int>(pairs[j]);
            (*result)[j]=float((pair&15)-8)*(*scale);
            (*result)[j+values/2]=float((pair>>4)-8)*(*scale);
        }
    } else {
        for (std::size_t i=0;i<values;++i) {
            const int pair=std::to_integer<int>(pairs[i%(values/2)]);
            const int code=i<values/2 ? pair%16 : pair/16;
            (*result)[i]=float(code-8)*(*scale);
        }
    }
    return result;
}
} // namespace titan::numeric::v1::q4

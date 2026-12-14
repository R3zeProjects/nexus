#include "titan/q8.hpp"

#include <bit>

namespace titan::numeric::v1::q8 {
Result<Block> decode(std::span<const std::byte> raw,Method method,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::signed_bits && method!=Method::arithmetic)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    const auto scale=numeric::v1::decode(1,raw.first(2));
    if (!scale) return std::unexpected(scale.error());

    // Every signed byte times a finite half is exactly representable in binary32.
    Result<Block> result(std::in_place);
    for (std::size_t i=0;i<values;++i) {
        const auto b=raw[i+2];
        const int q=method==Method::signed_bits ? std::bit_cast<std::int8_t>(b) :
                    std::to_integer<int>(b&std::byte{127})-std::to_integer<int>(b&std::byte{128});
        (*result)[i]=float(q)*(*scale);
    }
    return result;
}
} // namespace titan::numeric::v1::q8

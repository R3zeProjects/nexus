#include "titan/q5.hpp"
#include "q5_codes.hpp"

namespace titan::numeric::v1::q5 {
Result<Block> decode(std::span<const std::byte> raw,Method method,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::paired && method!=Method::linear)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    const auto scale=numeric::v1::decode(1,raw.first(2));
    if (!scale) return std::unexpected(scale.error());

    return detail::unpack(raw.last<20>(),method,[d=*scale](int code) noexcept {
        return float(code-16)*d;
    });
}
} // namespace titan::numeric::v1::q5

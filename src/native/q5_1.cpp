#include "titan/q5_1.hpp"
#include "q5_codes.hpp"

namespace titan::numeric::v1::q5_1 {
Result<Block> decode(std::span<const std::byte> raw,Method method,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Failure{Error::cancelled});
    if (method!=Method::paired && method!=Method::linear)
        return std::unexpected(Failure{Error::invalid_limits});
    if (raw.size()!=bytes) return std::unexpected(Failure{Error::invalid_width});
    const auto step=numeric::v1::decode(1,raw.first(2));
    if (!step) return std::unexpected(step.error());
    const auto offset=numeric::v1::decode(1,raw.subspan(2,2));
    if (!offset) return std::unexpected(offset.error());

    return q5::detail::unpack(raw.last<20>(),method,[d=*step,m=*offset](int code) noexcept {
        // Exact product for a half step and five bits. Round the sum to binary32.
        return float(code)*d+m;
    });
}
} // namespace titan::numeric::v1::q5_1

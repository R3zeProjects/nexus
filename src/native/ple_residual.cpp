#include "titan/ple_residual.hpp"

#include <cmath>

namespace titan::ple::v1 {
ResidualResult residual(std::span<const float> hidden,std::span<const float> gated,
                        std::span<const float> activated,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected("cancelled");
    if (hidden.size()!=residual_values || gated.size()!=residual_values || activated.size()!=residual_values)
        return std::unexpected("invalid_ple_residual_shape");
    if (!numeric::v1::environment_ok()) return std::unexpected("floating_environment");
    try {
        numeric::v1::Vector values(residual_values);
        for (std::size_t i=0;i<residual_values;++i) {
            if (!(i%256) && stop.stop_requested()) return std::unexpected("cancelled");
            const auto h=hidden[i],g=gated[i],a=activated[i];
            if (!std::isfinite(h) || !std::isfinite(g) || !std::isfinite(a))
                return std::unexpected("nonfinite_input");
            // Keep the 0.7.4 graph's inner ADD rounded before the outer ADD.
            const float mix=g+a;
            if (!std::isfinite(mix)) return std::unexpected("nonfinite_accumulator");
            const float output=h+mix;
            if (!std::isfinite(output)) return std::unexpected("nonfinite_accumulator");
            values[i]=output;
        }
        if (stop.stop_requested()) return std::unexpected("cancelled");
        return values;
    } catch (const std::bad_alloc&) {
        return std::unexpected("allocation_failed");
    }
}
} // namespace titan::ple::v1

#include "titan/ple_step.hpp"
#include "titan/ple_residual.hpp"
#include "ple_conv_internal.hpp"

#include <algorithm>
#include <cmath>

namespace titan::ple::v1 {
static_assert(conv_channels==residual_values && step_bytes==14648832);

StepResult step(const weights::v1::Store& store,Id token,std::span<const float> hidden,
                std::span<const Id> prior_ids,std::span<const float> conv_history,
                StepOptions options,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected("cancelled");
    if (hidden.size()!=conv_channels) return std::unexpected("invalid_ple_hidden");
    if (conv_history.size()!=conv_state_values) return std::unexpected("invalid_ple_conv_history");
    if (prior_ids.size()>2) return std::unexpected("invalid_history");
    if (options.arithmetic!=Arithmetic::ordered64 && options.arithmetic!=Arithmetic::scalar074)
        return std::unexpected("invalid_ple_arithmetic");
    if (!numeric::v1::environment_ok()) return std::unexpected("floating_environment");
    if (!std::ranges::all_of(conv_history,[](float x){return std::isfinite(x);}))
        return std::unexpected("nonfinite_input");
    if (options.weight_bytes<step_bytes) return std::unexpected("weight_limit");
    // Reject the later stage's unsupported profile without first reading the
    // projections. convolve() also checks its own admission when run on its own.
    if (const auto ok=detail::convolution_chunk(store,conv_weight_bytes);!ok)
        return std::unexpected(ok.error());

    const auto g=gate(store,token,hidden,prior_ids,options.arithmetic,gate_bytes,stop);
    if (!g) return std::unexpected(g.error());
    auto c=convolve(store,g->normalized,conv_history,conv_weight_bytes,stop);
    if (!c) return std::unexpected(c.error());
    auto output=residual(hidden,g->gated,c->activated,stop);
    if (!output) return std::unexpected(output.error());
    if (g->payload_bytes!=gate_bytes || c->payload_bytes!=conv_weight_bytes ||
        g->arithmetic!=options.arithmetic || output->size()!=conv_channels ||
        c->history.size()!=conv_state_values) return std::unexpected("internal_error");
    if (const auto ok=store.verify(stop);!ok) return std::unexpected(weights::v1::reason(ok.error()));
    return Stepped{g->rows,g->gates,std::move(*output),std::move(c->history),step_bytes,g->arithmetic};
}
} // namespace titan::ple::v1

#include "titan/qwen4_hc_combine.hpp"

#include "titan/numeric.hpp"

#include <array>
#include <cmath>
#include <new>

namespace titan::qwen4::hc::v1 {
namespace {
namespace num = titan::numeric::v1;
} // namespace

CombineResult combine(
    std::span<const float> residual,
    std::span<const float> block_out,
    std::span<const float> inject,
    std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected("cancelled");
    if (residual.size() != hidden_values || block_out.size() != width || inject.size() != streams) {
        return std::unexpected("invalid_hc_combine_input");
    }
    if (!num::environment_ok()) return std::unexpected("floating_environment");
    for (const float v : residual) if (!std::isfinite(v)) return std::unexpected("nonfinite_input");
    for (const float v : block_out) if (!std::isfinite(v)) return std::unexpected("nonfinite_input");
    for (const float v : inject) if (!std::isfinite(v)) return std::unexpected("nonfinite_input");

    std::array<float, streams> scatter{};
    for (Count s = 0; s < streams; ++s) {
        const float sig = 1.F / (1.F + std::exp(-inject[s]));
        const float w = sig * 2.F;
        if (!std::isfinite(w)) return std::unexpected("nonfinite_accumulator");
        scatter[s] = w;
    }

    try {
        Combined out{std::vector<float>(hidden_values)};
        for (Count s = 0; s < streams; ++s) {
            if (stop.stop_requested()) return std::unexpected("cancelled");
            const Count base = s * width;
            const float w = scatter[s];
            for (Count i = 0; i < width; ++i) {
                const float prod = block_out[i] * w;
                const float sum = residual[base + i] + prod;
                if (!std::isfinite(sum)) return std::unexpected("nonfinite_accumulator");
                out.hidden[base + i] = sum;
            }
        }
        if (!num::environment_ok()) return std::unexpected("floating_environment");
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected("allocation_failed");
    }
}
} // namespace titan::qwen4::hc::v1

#include "titan/qwen4_hc_prenorm.hpp"

#include "titan/numeric.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <new>

namespace titan::qwen4::hc::v1 {
namespace {
namespace cc = titan::catalog::v1;
namespace num = titan::numeric::v1;
using View = std::string_view;

constexpr View gamma_name = "blk.0.hc_attn_norm.weight";
constexpr float epsilon = 1.0e-6F;
constexpr Count f32_bytes = 4;
static_assert(hidden_values == 8192 && prenorm_bytes == hidden_values * f32_bytes);

bool scalar_eq(const cc::Catalog& c, View key, cc::Kind kind, cc::Atom value) noexcept {
    const auto* f = c.find(key);
    return f && f->type() == kind && f->at(0) == value;
}

bool profile_ok(const cc::Catalog& c) noexcept {
    return c.profile().architecture == "qwen4exp" &&
        scalar_eq(c, "qwen4exp.embedding_length", cc::Kind::u32, std::uint32_t(width)) &&
        scalar_eq(c, "qwen4exp.hyper_connection.count", cc::Kind::u32, std::uint32_t(streams)) &&
        scalar_eq(c, "qwen4exp.attention.layer_norm_rms_epsilon", cc::Kind::f32, epsilon);
}

bool gamma_ok(const cc::Catalog& c) noexcept {
    const auto* w = c.tensor(gamma_name);
    if (!w || w->rank != 1 || w->code != 0 || w->extent[0] != hidden_values || w->bytes != prenorm_bytes)
        return false;
    for (const auto& t : c.entries()) {
        const View name = t.name;
        if (name.starts_with("blk.0.hc_attn_norm.") && name != gamma_name) return false;
    }
    return true;
}

// Hero v0.7.4 scalar reference: square in F32, sum in F64, convert mean to F32 before +eps.
float stream_scale(std::span<const float> x) noexcept {
    double sum = 0.0;
    for (const float v : x) sum += static_cast<double>(v * v);
    if (!std::isfinite(sum)) return 0.F;
    const float mean = static_cast<float>(sum / double(width));
    const float denom = std::sqrt(mean + epsilon);
    if (!(denom > 0.F) || !std::isfinite(denom)) return 0.F;
    return 1.F / denom;
}
} // namespace

PrenormResult attn_prenorm(
    const wt::Store& store,
    std::span<const float> hidden,
    Count weight_limit,
    std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected("cancelled");
    if (hidden.size() != hidden_values) return std::unexpected("invalid_hc_hidden");
    if (!num::environment_ok()) return std::unexpected("floating_environment");
    for (const float x : hidden) {
        if (!std::isfinite(x)) return std::unexpected("nonfinite_input");
    }
    std::array<float, streams> scales{};
    for (Count s = 0; s < streams; ++s) {
        scales[s] = stream_scale(hidden.subspan(s * width, width));
        if (!(scales[s] > 0.F) || !std::isfinite(scales[s])) {
            return std::unexpected("nonfinite_accumulator");
        }
    }

    const auto* c = store.catalog();
    if (!c) return std::unexpected("store_closed");
    if (!profile_ok(*c)) return std::unexpected("unsupported_qwen4_hc_profile");
    if (!gamma_ok(*c)) return std::unexpected("invalid_qwen4_hc_norm");
    if (weight_limit < prenorm_bytes) return std::unexpected("weight_limit");

    const Count chunk = std::min(hidden_values, store.capacity() / f32_bytes);
    if (!chunk) return std::unexpected("window_too_small");
    const Count step_bytes = chunk * f32_bytes;
    const Count windows = (prenorm_bytes + step_bytes - 1) / step_bytes;

    auto gamma = num::read_row(store, gamma_name, 0, {}, stop);
    if (!gamma) return std::unexpected(num::reason(gamma.error()));
    if (gamma->size() != hidden_values) return std::unexpected("internal_error");

    try {
        Prenormed result{std::vector<float>(hidden_values), prenorm_bytes, windows};
        for (Count s = 0; s < streams; ++s) {
            if (stop.stop_requested()) return std::unexpected("cancelled");
            const Count base = s * width;
            const float sc = scales[s];
            for (Count i = 0; i < width; ++i) {
                const float g = (*gamma)[base + i];
                if (!std::isfinite(g)) return std::unexpected("nonfinite_weight");
                const float y = (hidden[base + i] * sc) * g;
                if (!std::isfinite(y)) return std::unexpected("nonfinite_accumulator");
                result.normalized[base + i] = y;
            }
        }
        if (const auto ok = store.verify(stop); !ok) return std::unexpected(wt::reason(ok.error()));
        if (!num::environment_ok()) return std::unexpected("floating_environment");
        return result;
    } catch (const std::bad_alloc&) {
        return std::unexpected("allocation_failed");
    }
}
} // namespace titan::qwen4::hc::v1

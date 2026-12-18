#include "ple_conv_internal.hpp"

#include <algorithm>
#include <cmath>

namespace titan::ple::v1 {
namespace {
namespace cc=titan::catalog::v1;
namespace num=titan::numeric::v1;
namespace wt=titan::weights::v1;
using Count=wt::Count;
using View=std::string_view;
constexpr View name="blk.1.ple_conv1d.weight";
constexpr Count scalar_bytes=4,record_bytes=conv_taps*scalar_bytes;
static_assert(conv_weight_bytes==131072 && conv_state_values==73728);

bool equals(const cc::Catalog& c,View key,std::uint32_t expected) noexcept {
    const auto* field=c.find(key);
    return field && field->type()==cc::Kind::u32 && field->at(0)==cc::Atom{expected};
}
bool supports(const cc::Catalog& c) noexcept {
    const auto& p=c.profile();
    const auto* layers=c.find("qwen4exp.ple.layers");
    const auto* w=c.tensor(name);
    if (p.architecture!="qwen4exp" || p.blocks<2 || p.width!=conv_width ||
        !equals(c,"qwen4exp.embedding_length",conv_width) ||
        !equals(c,"qwen4exp.hyper_connection.count",conv_streams) ||
        !equals(c,"qwen4exp.ple.conv_kernel",conv_taps) ||
        !equals(c,"qwen4exp.ple.ngram_size",conv_dilation) ||
        !layers || layers->type()!=cc::Kind::array || layers->element()!=cc::Kind::i32 ||
        layers->size()!=1 || layers->at(0)!=cc::Atom{std::int32_t{1}} ||
        !w || w->rank!=2 || w->code!=0 || w->extent[0]!=conv_taps ||
        w->extent[1]!=conv_channels || w->bytes!=conv_weight_bytes) return false;
    for (const auto& t:c.entries())
        if (View(t.name).starts_with("blk.1.ple_conv1d.") && t.name!=name) return false;
    return true;
}
bool finite(std::span<const float> values) noexcept {
    return std::ranges::all_of(values,[](float x){return std::isfinite(x);});
}
} // namespace

std::expected<Count,View> detail::convolution_chunk(const wt::Store& store,Count weight_bytes) noexcept {
    const auto* catalog=store.catalog();
    if (!catalog) return std::unexpected("store_closed");
    if (!supports(*catalog)) return std::unexpected("invalid_ple_conv");
    if (weight_bytes<conv_weight_bytes) return std::unexpected("weight_limit");
    const auto chunk=store.capacity()/record_bytes;
    if (!chunk) return std::unexpected("window_too_small");
    return chunk;
}

ConvResult convolve(const wt::Store& store,std::span<const float> normalized,
                    std::span<const float> history,Count weight_bytes,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected("cancelled");
    if (normalized.size()!=conv_channels) return std::unexpected("invalid_ple_normalized");
    if (history.size()!=conv_state_values) return std::unexpected("invalid_ple_conv_history");
    if (!num::environment_ok()) return std::unexpected("floating_environment");
    if (!finite(normalized) || !finite(history)) return std::unexpected("nonfinite_input");
    const auto chunk=detail::convolution_chunk(store,weight_bytes);
    if (!chunk) return std::unexpected(chunk.error());

    try {
        Convolved result;
        result.activated.resize(conv_channels);
        result.history.resize(conv_state_values);
        for (Count base=0;base<conv_channels;) {
            const auto n=std::min(*chunk,conv_channels-base);
            const auto window=store.read(name,{base*record_bytes,n*record_bytes},stop);
            if (!window) return std::unexpected(wt::reason(window.error()));
            ++result.windows;
            const auto bytes=window->bytes();
            for (Count c=0;c<n;++c) {
                if (!(c%256) && stop.stop_requested()) return std::unexpected("cancelled");
                float sum=0.F;
                for (Count k=0;k<conv_taps;++k) {
                    const auto w=num::decode(0,bytes.subspan(c*record_bytes+k*scalar_bytes,scalar_bytes));
                    if (!w) return std::unexpected(num::reason(w.error()));
                    const auto channel=base+c;
                    const float x=k+1==conv_taps ? normalized[channel]
                                                  : history[k*conv_dilation*conv_channels+channel];
                    // Match the direct scalar WHCN path in tap order, not im2col/mul_mat.
                    sum+=*w*x;
                    if (!std::isfinite(sum)) return std::unexpected("nonfinite_accumulator");
                }
                result.activated[base+c]=sum/(1.F+std::exp(-sum));
            }
            base+=n; // release the window before taking another
        }
        const auto tail=std::ranges::copy(history.subspan(conv_channels),result.history.begin()).out;
        std::ranges::copy(normalized,tail);
        if (const auto ok=store.verify(stop);!ok) return std::unexpected(wt::reason(ok.error()));
        result.payload_bytes=conv_weight_bytes;
        return result;
    } catch (const std::bad_alloc&) {
        return std::unexpected("allocation_failed");
    }
}
} // namespace titan::ple::v1

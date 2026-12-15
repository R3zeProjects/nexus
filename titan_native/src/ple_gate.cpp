#include "titan/ple_gate.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace titan::ple::v1 {
namespace {
namespace cc=titan::catalog::v1;
namespace num=titan::numeric::v1;
using View=std::string_view;
constexpr Count width=2048,streams=4,channels=width*streams;
constexpr float epsilon=1.0e-6F;
constexpr View key="blk.1.ple_norm_key.weight",query="blk.1.ple_norm_query.weight",
               conv="blk.1.ple_norm_conv.weight";
static_assert(gate_bytes==14517760);

bool supports(const cc::Catalog& c) noexcept {
    const auto* field=c.find("qwen4exp.attention.layer_norm_rms_epsilon");
    if (!field || field->type()!=cc::Kind::f32) return false;
    const auto eps=field->at(0);
    if (!eps || *eps!=cc::Atom{epsilon}) return false;
    for (const auto name:{key,query,conv}) {
        const auto* w=c.tensor(name);
        if (!w || w->rank!=1 || w->code!=0 || w->extent[0]!=channels || w->bytes!=channels*4)
            return false;
    }
    for (const auto& t:c.entries()) {
        const View name=t.name;
        if (name.starts_with("blk.1.ple_norm_") && name!=key && name!=query && name!=conv) return false;
    }
    return true;
}

// The scalar reference rounds each square in float32, sums in float64, and
// converts its mean to float32 before adding epsilon. Never normalize across streams.
float scale(std::span<const float> x) noexcept {
    double sum=0;
    for (const auto v:x) sum+=static_cast<double>(v*v);
    if (!std::isfinite(sum)) return 0.F;
    const float mean=static_cast<float>(sum/double(width));
    return 1.F/std::sqrt(mean+epsilon);
}
constexpr auto invalid=std::unexpected<View>{"nonfinite_accumulator"};
} // namespace

GateResult gate(const weights::v1::Store& store,Id token,std::span<const float> hidden,
                std::span<const Id> previous,Arithmetic arithmetic,Count weight_bytes,
                std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected("cancelled");
    if (hidden.size()!=channels) return std::unexpected("invalid_ple_hidden");
    if (!num::environment_ok()) return std::unexpected("floating_environment");
    for (const auto x:hidden) if (!std::isfinite(x)) return std::unexpected("nonfinite_input");
    std::array<float,streams> query_scale{};
    for (Count i=0;i<streams;++i) {
        query_scale[i]=scale(hidden.subspan(i*width,width));
        if (!(query_scale[i]>0.F)) return invalid;
    }
    const auto* c=store.catalog();
    if (!c) return std::unexpected("store_closed");
    if (!supports(*c)) return std::unexpected("invalid_ple_norm");
    if (weight_bytes<gate_bytes) return std::unexpected("weight_limit");
    auto p=project(arithmetic,store,token,previous,projection_bytes,stop);
    if (!p) return std::unexpected(p.error());
    auto wk=num::read_row(store,key,0,{},stop);
    if (!wk) return std::unexpected(num::reason(wk.error()));
    auto wq=num::read_row(store,query,0,{},stop);
    if (!wq) return std::unexpected(num::reason(wq.error()));
    auto wc=num::read_row(store,conv,0,{},stop);
    if (!wc) return std::unexpected(num::reason(wc.error()));

    Gated result;
    result.rows=p->rows;
    result.arithmetic=p->arithmetic;
    result.payload_bytes=gate_bytes;
    for (Count stream=0;stream<streams;++stream) {
        if (stop.stop_requested()) return std::unexpected("cancelled");
        const auto base=stream*width;
        auto work=std::span(p->key).subspan(base,width);
        const float kscale=scale(work);
        if (!(kscale>0.F)) return invalid;
        double sum=0;
        for (Count i=0;i<width;++i) {
            const float k=work[i]*kscale*(*wk)[base+i];
            const float q=hidden[base+i]*query_scale[stream]*(*wq)[base+i];
            sum+=static_cast<double>(k*q);
        }
        if (!std::isfinite(sum) || std::abs(sum)>std::numeric_limits<float>::max()) return invalid;
        const float score=static_cast<float>(sum)*(1.F/std::sqrt(float(width)));
        if (!std::isfinite(score)) return invalid;
        const float sign=score>0.F?1.F:score<0.F?-1.F:0.F;
        const float sig=sign*std::sqrt(std::max(std::abs(score),1.0e-6F));
        const float factor=1.F/(1.F+std::exp(-sig));
        result.gates[stream]=factor;
        for (Count i=0;i<width;++i) work[i]=p->value[i]*factor;
        const float vscale=scale(work);
        if (!(vscale>0.F)) return invalid;
        for (Count i=0;i<width;++i) {
            const float normalized=work[i]*vscale*(*wc)[base+i];
            if (!std::isfinite(normalized)) return invalid;
            (*wc)[base+i]=normalized;
        }
    }
    if (const auto ok=store.verify(stop);!ok) return std::unexpected(weights::v1::reason(ok.error()));
    result.gated=std::move(p->key);
    result.normalized=std::move(*wc);
    return result;
}
} // namespace titan::ple::v1

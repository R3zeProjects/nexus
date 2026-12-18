#include "titan/ple_project.hpp"
#include "titan/q5_k.hpp"

namespace titan::ple::v1 {
namespace {
namespace cc=titan::catalog::v1;
namespace num=titan::numeric::v1;
using View=std::string_view;
constexpr View key="blk.1.ple_key.weight",value="blk.1.ple_value.weight";
constexpr Count width=2048,streams=4;
static_assert(num::q5_k::values==256 && num::q5_k::bytes==176);
static_assert(projection_bytes==14419456);

double scalar074(double sum,float w,float x) noexcept {
    return sum+static_cast<double>(w*x);
}
bool matches(const cc::Catalog& c,View name,Count rows) noexcept {
    const auto* tensor=c.tensor(name);
    return tensor && tensor->rank==2 && tensor->code==13 && tensor->extent[0]==width &&
           tensor->extent[1]==rows && tensor->bytes==rows*(width/num::q5_k::values)*num::q5_k::bytes;
}
bool profile(const cc::Catalog& c) noexcept {
    const auto* layer=c.find("qwen4exp.ple.layers");
    const auto* hc=c.find("qwen4exp.hyper_connection.count");
    const auto* size=c.find("qwen4exp.embedding_length");
    if (!size || size->type()!=cc::Kind::u32 || c.profile().width!=width ||
        !hc || hc->type()!=cc::Kind::u32 ||
        !layer || layer->type()!=cc::Kind::array || layer->element()!=cc::Kind::i32 ||
        layer->size()!=1 || !matches(c,key,width*streams) || !matches(c,value,width)) return false;
    const auto count=hc->at(0),index=layer->at(0);
    if (!count || *count!=cc::Atom{Id{streams}} || !index || *index!=cc::Atom{std::int32_t{1}}) return false;
    // Refuse unhandled scales, biases and side tensors on these three roles.
    for (const auto& t:c.entries()) {
        const View name=t.name;
        if ((name.starts_with("per_layer_token_embd.") && name!="per_layer_token_embd.weight") ||
            (name.starts_with("blk.1.ple_key.") && name!=key) ||
            (name.starts_with("blk.1.ple_value.") && name!=value)) return false;
    }
    return true;
}
} // namespace

ProjectResult project(const weights::v1::Store& store,Id token,std::span<const Id> previous,
                      Count weight_bytes,std::stop_token stop) noexcept {
    return project(Arithmetic::ordered64,store,token,previous,weight_bytes,stop);
}

ProjectResult project(Arithmetic arithmetic,const weights::v1::Store& store,Id token,
                      std::span<const Id> previous,Count weight_bytes,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected("cancelled");
    num::Options options;
    switch (arithmetic) {
    case Arithmetic::ordered64:options.reduce=num::ordered;break;
    case Arithmetic::scalar074:options.reduce=scalar074;break;
    default:return std::unexpected("invalid_ple_arithmetic");
    }
    const auto* catalog=store.catalog();
    if (!catalog) return std::unexpected("store_closed");
    if (!profile(*catalog)) return std::unexpected("invalid_ple_projection");
    if (weight_bytes<projection_bytes) return std::unexpected("weight_limit");
    if (store.capacity()<num::q5_k::bytes) return std::unexpected("window_too_small");
    const auto input=read(store,token,previous,stop);
    if (!input) return std::unexpected(input.error());
    auto k=num::matvec(store,key,input->values,options,stop);
    if (!k) return std::unexpected(num::reason(k.error()));
    auto v=num::matvec(store,value,input->values,options,stop);
    if (!v) return std::unexpected(num::reason(v.error()));
    if (k->size()!=streams*width || v->size()!=width || input->payload_bytes!=16*96)
        return std::unexpected("internal_error");
    if (const auto ok=store.verify(stop);!ok) return std::unexpected(weights::v1::reason(ok.error()));
    return Projection{input->rows,std::move(*k),std::move(*v),projection_bytes,arithmetic};
}
} // namespace titan::ple::v1

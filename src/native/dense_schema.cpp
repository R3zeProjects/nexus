#include "dense_detail.hpp"

#include <algorithm>
#include <bit>

namespace titan::dense::v1 {
namespace {
using namespace detail;
using C=cc::Catalog;
constexpr Word fixed=3,per_layer=12;
static_assert(static_cast<Word>(Role::attn_norm)==fixed);
static_assert(static_cast<Word>(Role::down)+1==fixed+per_layer);

template<class T> T scalar(const C& c,View key,cc::Kind type) {
    const auto* f=c.find(key);
    require(f && f->type()==type,E::invalid_metadata);
    const auto atom=f->at(0);
    require(atom && std::holds_alternative<T>(*atom),E::invalid_metadata);
    return std::get<T>(*atom);
}
Word axis(const C& c,View key,Word max) {
    const auto n=scalar<Word>(c,key,cc::Kind::u32);
    require(n && n<=max,E::invalid_metadata);
    return n;
}
float coefficient(const C& c,View key) {
    const auto x=scalar<float>(c,key,cc::Kind::f32);
    require((std::bit_cast<Word>(x)&0x7f800000U)!=0x7f800000U,E::invalid_metadata);
    return x;
}
Shape geometry(const C& c) {
    require(c.profile().architecture=="qwen2",E::unsupported_architecture);
    constexpr View known[]{
        "qwen2.context_length","qwen2.embedding_length","qwen2.block_count",
        "qwen2.attention.head_count","qwen2.attention.head_count_kv","qwen2.attention.causal",
        "qwen2.feed_forward_length","qwen2.rope.dimension_count","qwen2.rope.freq_base",
        "qwen2.attention.layer_norm_rms_epsilon","qwen2.attention.key_length",
        "qwen2.attention.value_length"
    };
    for (const auto& f:c.fields()) {
        const View key=f.first;
        if (key.starts_with("qwen2."))
            require(std::ranges::find(known,key)!=std::end(known),E::unsupported_feature);
    }
    // S1 has already checked attention.causal. V is assigned only after S22.
    const Axes a{axis(c,"qwen2.embedding_length",8192),axis(c,"qwen2.feed_forward_length",32768),
                 0,axis(c,"qwen2.block_count",128),axis(c,"qwen2.context_length",1U<<20)};
    const Word h=axis(c,"qwen2.attention.head_count",256);
    const Word g=axis(c,"qwen2.attention.head_count_kv",h);
    require(h%g==0 && a.model%h==0,E::invalid_metadata);
    const Word d=a.model/h;
    require(d%2==0,E::invalid_metadata);
    for (View key:{"qwen2.rope.dimension_count","qwen2.attention.key_length",
                   "qwen2.attention.value_length"})
        if (c.find(key)) require(axis(c,key,d)==d,E::invalid_metadata);
    const auto eps=coefficient(c,"qwen2.attention.layer_norm_rms_epsilon");
    const auto base=coefficient(c,"qwen2.rope.freq_base");
    require(eps>0 && eps<=1 && base>=1 && base<=1.e9F,E::invalid_metadata);
    return {a,{h,g,d,g*d},eps,base};
}
Count stride(Word code,Count columns,bool matrix) {
    if (code==0) return columns*4;
    require(matrix,E::unsupported_layout);
    if (code==1 || code==30) return columns*2;
    require(columns%32==0,E::unsupported_layout);
    const Count bytes=code==2 ? 18U : code==3 ? 20U : code==8 ? 34U : 0U;
    require(bytes!=0,E::unsupported_layout);
    return (columns/32)*bytes;
}
struct Spec { Role role; View suffix; Word columns,rows=0; };
using R=Role;
Word route(R role,Word layer) {
    const auto r=static_cast<Word>(role);
    return r<fixed ? r : r+per_layer*layer;
}
} // namespace

std::optional<Word> Schema::slot(Role role,Word layer) const noexcept {
    const auto r=static_cast<Word>(role);
    if (r>=fixed+per_layer || (r<fixed ? layer!=global : layer>=shape_.axes.layers))
        return std::nullopt;
    return routes_[route(role,layer)];
}

Result<Owner> bind(const cc::Catalog& c,std::stop_token stop) noexcept {
    return detail::checked<Owner>([&]() -> Owner {
        poll(stop);
        auto m=std::unique_ptr<Schema>(new Schema);
        m->shape_=geometry(c);
        auto vocab=tok::load(c,stop);
        poll(stop);
        if (!vocab) throw Failure{E::dictionary,{},vocab.error()};
        m->vocab_=std::move(*vocab);
        auto& a=m->shape_.axes;
        a.vocab=m->vocab_->size();
        require(a.vocab && a.vocab<=262144,E::invalid_metadata);
        const Word roles=fixed+a.layers*per_layer;
        const bool explicit_head=c.tensor("output.weight")!=nullptr;
        require(c.entries().size()==roles-(explicit_head?0U:1U),E::invalid_tensor);
        m->files_.resize(c.entries().size());
        m->routes_.resize(roles);
        auto install=[&](Word layer,const std::string& prefix,Spec spec) {
            const auto name=prefix+std::string(spec.suffix);
            const auto* t=c.tensor(name);
            require(t && t->rank==(spec.rows?2U:1U) && t->extent[0]==spec.columns &&
                    (!spec.rows || t->extent[1]==spec.rows),E::invalid_tensor);
            const auto width=stride(t->code,spec.columns,spec.rows!=0);
            const auto rows=std::max(spec.rows,1U);
            // Axes, including V, are bounded above before multiplying.
            require(t->bytes==width*rows,E::invalid_tensor);
            const auto id=static_cast<Word>(t-c.entries().data());
            require(m->files_[id].name.empty(),E::invalid_tensor);
            m->files_[id]={name,spec.role,layer,t->code,{t->start,t->bytes,width,spec.columns,rows}};
            m->routes_[route(spec.role,layer)]=id;
        };
        const auto d=a.model,k=m->shape_.heads.kv;
        install(global,"",{R::embedding,"token_embd.weight",d,a.vocab});
        install(global,"",{R::final_norm,"output_norm.weight",d});
        if (explicit_head) install(global,"",{R::logits,"output.weight",d,a.vocab});
        else m->routes_[route(R::logits,global)]=m->routes_[route(R::embedding,global)];
        const Spec layer_specs[]{
            {R::attn_norm,"attn_norm.weight",d},{R::query,"attn_q.weight",d,d},
            {R::query_bias,"attn_q.bias",d},{R::key,"attn_k.weight",d,k},
            {R::key_bias,"attn_k.bias",k},{R::value,"attn_v.weight",d,k},
            {R::value_bias,"attn_v.bias",k},{R::attention_output,"attn_output.weight",d,d},
            {R::ffn_norm,"ffn_norm.weight",d},{R::gate,"ffn_gate.weight",d,a.hidden},
            {R::up,"ffn_up.weight",d,a.hidden},{R::down,"ffn_down.weight",a.hidden,d}
        };
        static_assert(std::size(layer_specs)==per_layer);
        for (Word i=0;i<a.layers;++i) {
            poll(stop);
            const auto prefix="blk."+std::to_string(i)+".";
            for (auto spec:layer_specs) install(i,prefix,spec);
        }
        poll(stop);
        return m;
    });
}

View reason(Failure f) noexcept {
    using E=Error;
    switch (f.code) {
    case E::cancelled:return "cancelled";
    case E::unsupported_architecture:return "unsupported_architecture";
    case E::unsupported_feature:return "unsupported_feature";
    case E::invalid_metadata:return "invalid_metadata";
    case E::dictionary:return tok::reason(f.token);
    case E::invalid_tensor:return "invalid_tensor";
    case E::unsupported_layout:return "unsupported_layout";
    case E::invalid_limits:return "invalid_limits";
    case E::context_exceeded:return "context_exceeded";
    case E::weight_limit:return "weight_limit";
    case E::window_too_small:return "window_too_small";
    case E::budget_exhausted:return "budget_exhausted";
    case E::storage:return wt::reason(f.storage);
    case E::allocation_failed:return "allocation_failed";
    case E::internal_error:return "internal_error";
    }
    return "internal_error";
}
} // namespace titan::dense::v1

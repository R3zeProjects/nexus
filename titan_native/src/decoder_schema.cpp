#include "decoder_detail.hpp"
#include "packed_layout.hpp"

#include <algorithm>
#include <bit>
#include <string>

namespace titan::decoder::v1::detail {
namespace {
namespace cat=titan::catalog::v1;
using E=Error;
using Model=cat::Catalog;

template<class T> T scalar(const Model& model,View key,cat::Kind kind) {
    const auto* item=model.find(key);
    ensure(item && item->type()==kind,E::invalid_metadata);
    const auto val=item->at(0);
    ensure(val && std::holds_alternative<T>(*val),E::invalid_metadata);
    return std::get<T>(*val);
}

Count integer(const Model& m,View key) {
    return scalar<cat::Word>(m,key,cat::Kind::u32);
}
double decimal(const Model& m,View key) {
    const float val=scalar<float>(m,key,cat::Kind::f32);
    ensure((std::bit_cast<cat::Word>(val)&0x7f800000U)!=0x7f800000U,E::invalid_metadata);
    return val;
}

Shape profile(const Model& m) {
    ensure(m.profile().architecture=="llama",E::unsupported_architecture);
    constexpr View known[]{
        "llama.context_length","llama.embedding_length","llama.block_count",
        "llama.attention.head_count","llama.attention.head_count_kv","llama.attention.causal",
        "llama.feed_forward_length","llama.rope.dimension_count","llama.rope.freq_base",
        "llama.attention.layer_norm_rms_epsilon"
    };
    // The catalog has already checked the type and value of attention.causal.
    for (const auto& item:m.fields()) {
        const View key=item.first;
        if (key.starts_with("llama."))
            ensure(std::ranges::find(known,key)!=std::end(known),E::unsupported_feature);
    }
    const auto* tokens=m.find("tokenizer.ggml.tokens");
    ensure(tokens && tokens->type()==cat::Kind::array && tokens->element()==cat::Kind::string,
           E::invalid_metadata);
    const Widths a{
        integer(m,"llama.embedding_length"),integer(m,"llama.feed_forward_length"),tokens->size(),
        integer(m,"llama.block_count"),integer(m,"llama.context_length")
    };
    ensure(a.model && a.model<=8192 && a.hidden && a.hidden<=32768 && a.vocab>=2 &&
           a.vocab<=262144 && a.layers && a.layers<=128 && a.context,E::invalid_metadata);
    const Count heads=integer(m,"llama.attention.head_count");
    // An absent optional KV head count denotes MHA. Never infer a smaller
    // head count from a tensor; inventory() validates every K/V shape.
    constexpr View kv_heads="llama.attention.head_count_kv";
    const Count groups=m.find(kv_heads) ? integer(m,kv_heads) : heads;
    ensure(heads && heads<=256 && groups && !(heads%groups) && !(a.model%heads),E::invalid_metadata);
    const Count depth=a.model/heads;
    ensure(!(depth%2) && depth==integer(m,"llama.rope.dimension_count"),E::invalid_metadata);

    const double eps=decimal(m,"llama.attention.layer_norm_rms_epsilon");
    const double base=m.find("llama.rope.freq_base") ? decimal(m,"llama.rope.freq_base") : 10000.;
    ensure(eps>0 && eps<=1 && base>=1 && base<=1.e9,E::invalid_metadata);
    return {a,{heads,groups,depth,groups*depth},eps,base};
}

void require_tensor(const Model& m,View name,Count cols,Count rows=0) {
    const auto* t=m.tensor(name);
    ensure(t && t->rank==(rows?2U:1U) && t->extent[0]==cols && (!rows || t->extent[1]==rows),
           E::invalid_tensor);
    const auto* format=num::packed::find(t->code);
    const bool packed=rows && format && cols%format->columns()==0;
    ensure(t->code==0 || t->code==1 || t->code==30 || packed,E::unsupported_layout);
}

void inventory(const Model& m,const Shape& shape,std::stop_token stop) {
    const auto& a=shape.axes;
    const Count d=a.model;
    ensure(m.entries().size()==3+9*a.layers,E::invalid_tensor);
    require_tensor(m,"token_embd.weight",d,a.vocab);
    require_tensor(m,"output_norm.weight",d);
    require_tensor(m,"output.weight",d,a.vocab);
    for (Count i=0;i<a.layers;++i) {
        checkpoint(stop);
        const auto block=std::string("blk.")+std::to_string(i)+".";
        require_tensor(m,block+"attn_norm.weight",d);
        require_tensor(m,block+"attn_q.weight",d,d);
        require_tensor(m,block+"attn_k.weight",d,shape.heads.kv);
        require_tensor(m,block+"attn_v.weight",d,shape.heads.kv);
        require_tensor(m,block+"attn_output.weight",d,d);
        require_tensor(m,block+"ffn_norm.weight",d);
        require_tensor(m,block+"ffn_gate.weight",d,a.hidden);
        require_tensor(m,block+"ffn_up.weight",d,a.hidden);
        require_tensor(m,block+"ffn_down.weight",a.hidden,d);
    }
}
} // namespace

Plan admit(const wt::Store& store,Prompt input,Token steps,Options opts,std::stop_token stop) {
    checkpoint(stop);
    ensure(!input.empty() && input.size()<=max_context && steps && steps<=max_steps,E::invalid_request);
    ensure(opts.bytes && opts.bytes<=max_budget && opts.reduce,E::invalid_limits);
    const Model* m=store.catalog();
    ensure(m,E::store_closed);
    const Shape shape=profile(*m);
    inventory(*m,shape,stop);
    const auto& a=shape.axes;
    for (Token id:input) ensure(id<a.vocab,E::invalid_id);
    ensure(!opts.stop_id || *opts.stop_id<a.vocab,E::invalid_id);
    ensure(input.size()+steps<=std::min(a.context,max_context),E::context_exceeded);
    const Count positions=input.size()+steps-1;
    // Each factor was bounded above: even 8*128*4096*8192 fits uint64_t.
    const Count kv=8*a.layers*positions*shape.heads.kv;
    // Matrix operations do not overlap. Only one decoded numerical block is live.
    const bool packed=std::ranges::any_of(m->entries(),[](const auto& t){ return num::packed::find(t.code)!=nullptr; });
    const Count scratch=4*(16*a.model+6*a.hidden+2*a.vocab+max_steps)+8*positions
                       +(packed ? sizeof(num::packed::Block) : 0U);
    ensure(kv+scratch<=opts.bytes,E::budget_exhausted);
    checkpoint(stop);
    return {shape,positions,kv,scratch};
}
} // namespace titan::decoder::v1::detail

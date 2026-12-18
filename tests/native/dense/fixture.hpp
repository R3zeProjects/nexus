#pragma once
#include "../qwen2/fixture.hpp"
#include "titan/dense.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

namespace dense_test {
using namespace sample;
namespace q=titan::dense::v1;
using E=q::Error;
using R=q::Role;
struct Tensor {
    std::string name;
    W width,rows=0,type=0;
    U bytes() const {
        const U row=type==0 ? 4U*width : (type==1 || type==30) ? 2U*width :
                    (width/32U)*(type==2 ? 18U : type==3 ? 20U : type==6 ? 22U : 34U);
        return row*std::max(rows,1U);
    }
};
struct Image {
    qfixture::Fixture lex;
    std::vector<Tensor> tensors;
    struct {W d=32,f=64,l=2,h=4,g=2,c=32768;} dims;
    float base=1.e6F,eps=1.e-6F;
    V missing,extra;
    W extra_value=0;
    bool wrong_base=false;
    explicit Image(W n=2,bool separate=true) {
        dims.l=n;
        if (separate) tensors.push_back({"output.weight",32,273,8});
        for (W i=0;i<n;++i) {
            const auto b="blk."+std::to_string(i)+".";
            const Tensor data[]{
                {b+"attn_norm.weight",32},{b+"attn_q.weight",32,32,2},
                {b+"attn_q.bias",32},{b+"attn_k.weight",32,16,3},
                {b+"attn_k.bias",16},{b+"attn_v.weight",32,16,1},
                {b+"attn_v.bias",16},{b+"attn_output.weight",32,32,30},
                {b+"ffn_norm.weight",32},{b+"ffn_gate.weight",32,64,0},
                {b+"ffn_up.weight",32,64,2},{b+"ffn_down.weight",64,32,2}
            };
            tensors.insert(tensors.end(),std::begin(data),std::end(data));
        }
        tensors.push_back({"token_embd.weight",32,273,2});
        tensors.push_back({"output_norm.weight",32});
    }
    Bytes bytes() const {
        Writer meta,header,payload;
        U count=0;
        auto field=[&](V key,W type){
            meta.text(key);meta.put(type);++count;
        };
        auto text=[&](V key,V v){field(key,8);meta.text(v);};
        auto number=[&](V key,W v){if (key!=missing) {field(key,4);meta.put(v);}};
        auto decimal=[&](V key,float v){if (key!=missing) {field(key,6);meta.put(v);}};
        auto array=[&](V key,W type,U n){field(key,9);meta.put(type);meta.put(n);};
        text("general.architecture",lex.architecture);
        text("tokenizer.ggml.model",lex.model);text("tokenizer.ggml.pre",lex.pre);
        array("tokenizer.ggml.tokens",8,lex.names.size());for (const auto& t:lex.names) meta.text(t);
        array("tokenizer.ggml.token_type",5,lex.types.size());for (auto t:lex.types) meta.put(t);
        array("tokenizer.ggml.merges",8,lex.merges.size());for (const auto& pair:lex.merges) meta.text(pair);
        number("tokenizer.ggml.bos_token_id",lex.bos);number("tokenizer.ggml.eos_token_id",lex.eos);
        number("tokenizer.ggml.padding_token_id",lex.pad);
        number("qwen2.embedding_length",dims.d);number("qwen2.feed_forward_length",dims.f);
        number("qwen2.block_count",dims.l);number("qwen2.context_length",dims.c);
        number("qwen2.attention.head_count",dims.h);number("qwen2.attention.head_count_kv",dims.g);
        if (wrong_base) number("qwen2.rope.freq_base",1000000);
        else decimal("qwen2.rope.freq_base",base);
        decimal("qwen2.attention.layer_norm_rms_epsilon",eps);
        if (!extra.empty()) number(extra,extra_value);
        header.put(W{0x46554747});header.put(W{3});header.put(U(tensors.size()));header.put(count);
        header.raw.insert(header.raw.end(),meta.raw.begin(),meta.raw.end());
        for (const auto& t:tensors) {
            payload.align();
            header.text(t.name);header.put(W(t.rows?2:1));header.put(U(t.width));
            if (t.rows) header.put(U(t.rows));
            header.put(t.type);header.put(U(payload.raw.size()));
            for (U i=0;i<t.bytes();++i) payload.raw.push_back(B((i*13+payload.raw.size()+3)%256));
        }
        header.align();
        header.raw.insert(header.raw.end(),payload.raw.begin(),payload.raw.end());
        return std::move(header.raw);
    }
    cc::Owner catalog() const {
        const auto raw=bytes();cc::Memory src(raw);
        auto c=cc::scan(src);CHECK(c);return std::move(*c);
    }
    q::Owner schema() const {
        auto model=q::bind(*catalog());CHECK(model);return std::move(*model);
    }
    wt::Store store(U window=16384) const {
        return sample::open(std::make_shared<Source>(bytes()),window);
    }
};
template<class T> void failure(const q::Result<T>& r,E error) {
    CHECK(!r && r.error().code==error && !q::reason(r.error()).empty());
}
} // namespace dense_test

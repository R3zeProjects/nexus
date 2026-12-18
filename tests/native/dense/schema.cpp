#include "fixture.hpp"
#include <limits>

namespace {
using namespace dense_test;
void basic() {
    for (bool separate:{false,true}) {
        const auto m=Image(2,separate).schema();
        CHECK(m->shape().axes.model==32 && m->shape().axes.vocab==273);
        CHECK(m->shape().heads.depth==8 && m->shape().heads.kv==16);
        CHECK(m->shape().heads.groups==2 && m->shape().heads.count==4);
        CHECK(m->vocabulary().size()==273 && m->vocabulary().bos()==266);
        CHECK(m->entries().size()==(separate?27U:26U));
        CHECK(m->slot(R::embedding) && m->slot(R::logits));
        CHECK((m->slot(R::embedding)!=m->slot(R::logits))==separate);
        CHECK(m->entries()[*m->slot(R::logits)].code==(separate?8U:2U));
        CHECK(m->entries()[*m->slot(R::value_bias,1)].name=="blk.1.attn_v.bias");
        CHECK(!m->slot(R::query) && !m->slot(R::query,2) && !m->slot(R::embedding,0));
        CHECK(!m->slot(static_cast<R>(255),0));
        auto moved=std::move(*m->vocabulary().encode("abc"));
        CHECK(moved.size()==1 && moved.front()==259);
    }
}
template<class Change> void reject(Change change,E e=E::invalid_metadata) {
    Image f;change(f);
    failure(q::bind(*f.catalog()),e);
}
void profile() {
    for (auto arch:{"llama","qwen2moe","qwen2vl","qwen3","qwen4exp"})
        reject([&](auto& f){f.lex.architecture=arch;},E::unsupported_architecture);
    reject([](auto& f){f.lex.pre="qwen4";},E::dictionary);
    reject([](auto& f){f.lex.merges.clear();},E::dictionary);
    for (V name:{"qwen2.embedding_length","qwen2.feed_forward_length","qwen2.context_length",
                 "qwen2.block_count","qwen2.rope.freq_base","qwen2.attention.head_count",
                 "qwen2.attention.head_count_kv","qwen2.attention.layer_norm_rms_epsilon"})
        reject([&](auto& f){f.missing=name;});
    reject([](auto& f){f.wrong_base=true;});
    for (auto key:{"qwen2.rope.scaling.type","qwen2.attention.sliding_window","qwen2.extra"})
        reject([key](auto& f){f.extra=key;},E::unsupported_feature);
    for (auto key:{"qwen2.rope.dimension_count","qwen2.attention.key_length","qwen2.attention.value_length"}) {
        Image f;f.extra=key;f.extra_value=8;
        CHECK(f.schema()->shape().heads.depth==8);
        f.extra_value=7;failure(q::bind(*f.catalog()),E::invalid_metadata);
    }
}
void axes() {
    for (W n:{0U,UINT32_MAX}) {
        reject([n](auto& f){f.dims.d=n;});reject([n](auto& f){f.dims.f=n;});
        reject([n](auto& f){f.dims.c=n;});reject([n](auto& f){f.dims.l=n;});
        reject([n](auto& f){f.dims.h=n;});reject([n](auto& f){f.dims.g=n;});
    }
    reject([](auto& f){f.dims.h=6;});
    reject([](auto& f){f.dims.g=3;});
    reject([](auto& f){f.dims.d=28;});
    reject([](auto& f){f.dims.h=512;f.dims.d=1024;});
    for (float x:{-1.F,0.F,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        reject([x](auto& f){f.eps=x;});reject([x](auto& f){f.base=x;});
    }
    reject([](auto& f){f.base=2.e9F;});
    reject([](auto& f){f.eps=1.001F;});
    Image f;f.base=1;f.eps=1;CHECK(f.schema());
    f.base=1.e9F;f.dims.c=1U<<20;CHECK(f.schema());
}
void missing() {
    for (std::size_t i=1;i<27;++i) {
        reject([i](auto& f){f.tensors.erase(f.tensors.begin()+static_cast<std::ptrdiff_t>(i));},E::invalid_tensor);
        reject([i](auto& f){f.tensors[i].name+="X";},E::invalid_tensor);
    }
    reject([](auto& f){f.tensors.push_back({"blk.0.ffn_up.bias",64});},E::invalid_tensor);
    reject([](auto& f){f.tensors.at(0).rows=272;},E::invalid_tensor);
    reject([](auto& f){f.tensors.at(0).rows=0;},E::invalid_tensor);
    reject([](auto& f){f.tensors.at(5).width=32;},E::invalid_tensor);
    reject([](auto& f){f.tensors.at(3).rows=1;},E::invalid_tensor);
    reject([](auto& f){f.tensors.at(7).rows=1;},E::invalid_tensor);
}
void formats() {
    for (W type:{0U,1U,2U,3U,8U,30U}) {
        Image f;f.tensors.front().type=type;
        const auto m=f.schema();
        const auto& t=m->entries().front();
        CHECK(t.code==type && t.data.bytes==f.tensors.front().bytes() && t.data.rows==273);
    }
    reject([](auto& f){f.tensors[0].type=6;},E::unsupported_layout);
    reject([](auto& f){f.tensors[3].type=1;},E::unsupported_layout);
    reject([](auto& f){f.tensors.back().type=2;},E::unsupported_layout);
    Image f(12);std::ranges::sort(f.tensors,{},&Tensor::name);
    const auto m=f.schema();
    CHECK(m->slot(R::query,10)<m->slot(R::query,2));
    for (W i=0;i<12;++i) {
        for (unsigned k=3;k<15;++k) {
            const auto role=static_cast<R>(k);
            const auto binding=m->slot(role,i);CHECK(binding);
            const auto& x=m->entries()[*binding];
            CHECK(x.layer==i && x.role==role && x.name.starts_with("blk."+std::to_string(i)+"."));
        }
    }
}
void cancellation() {
    auto c=Image{}.catalog();
    std::stop_source stop;stop.request_stop();
    failure(q::bind(*c,stop.get_token()),E::cancelled);
    CHECK(q::bind(*c));
}
void group(int n) {
    switch (n) {
    case 1:basic();break;case 2:profile();break;case 3:axes();break;
    case 4:missing();break;case 5:formats();break;case 6:cancellation();break;
    default:CHECK(false);
    }
}
}
int main(int n,char** v) {return test::run(n,v,6,group);}

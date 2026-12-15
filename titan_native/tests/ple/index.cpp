#include "titan/ple.hpp"
#include "../numeric/fixture.hpp"

namespace {
using namespace sample;
namespace p=titan::ple::v1;
using E=p::Error;

p::Result<p::Index> build(V change={}) {
    Writer w;
    w.put(W{0x46554747});w.put(W{3});w.put(U{1});w.put(U{14});
    auto text=[&](V k,V x){w.text(k);w.put(W{8});w.text(x);};
    auto number=[&](V k,W x){w.text(k);w.put(W{4});w.put(x);};
    auto array=[&](V k,W type,U n){w.text(k);w.put(W{9});w.put(type);w.put(n);};
    text("general.architecture",change=="arch"?"qwen2":"qwen4exp");
    text("tokenizer.ggml.model","gpt2");text("tokenizer.ggml.pre",change=="pre"?"qwen2":"qwen4");
    array("tokenizer.ggml.tokens",8,5);
    for (V t:{"a","b","<|endoftext|>","<|im_end|>","d"}) w.text(t);
    number("qwen4exp.block_count",2);
    array("qwen4exp.attention.recurrent_layers",7,2);w.put(std::uint8_t{0});w.put(std::uint8_t{1});
    array("qwen4exp.ple.layers",5,1);w.put(std::int32_t(change=="layer"?0:1));
    number("qwen4exp.ple.ngram_size",change=="gram"?4U:3U);
    number("qwen4exp.ple.heads_per_ngram",8);
    number("qwen4exp.embedding_length_per_layer_input",128);
    number("qwen4exp.ple.eos_token_id",change=="eos"?3U:2U);
    array("qwen4exp.ple.layer_multipliers",10,3);
    w.put(change=="zero"?U{0}:U{UINT64_MAX});w.put(U{17});w.put(U{37});
    const U count=change=="short"?15:16;
    array("qwen4exp.ple.head_offsets",10,count);
    for (U i=0;i<count;++i) w.put(i==15 && change=="overlap"?U{0}:i*11);
    array("qwen4exp.ple.head_vocab_sizes",10,16);
    for (U i=0;i<16;++i)
        w.put(i!=15?U{11}:change=="empty"?U{0}:change=="overflow"?U{UINT64_MAX}:U{11});
    w.text(change=="table"?"other":"per_layer_token_embd.weight");
    w.put(W{2});w.put(U{128});w.put(U{176});w.put(W{7});w.put(U{0});w.align();
    w.raw.resize(w.raw.size()+176*96);
    cc::Memory source(w.raw);
    auto catalog=cc::scan(source);CHECK(catalog);
    return p::Index::bind(**catalog); // returned Index outlives catalog and fixture bytes
}
template<class T> void rejected(const p::Result<T>& result,E error) {
    CHECK(!result && result.error()==error);
}
void group(int id) {
    if (id==1) {
        for (auto k:{"pre","arch"}) rejected(build(k),E::unsupported_profile);
        for (auto k:{"gram","layer","eos","short","zero"}) rejected(build(k),E::invalid_metadata);
        for (auto k:{"empty","overflow","overlap"}) rejected(build(k),E::invalid_range);
        rejected(build("table"),E::invalid_table);
    } else if (id==2) {
        const auto index=build();CHECK(index);
        const auto start=index->rows(4);CHECK(start);
        CHECK(start==index->rows(4,std::array<W,2>{1,2}));
        CHECK(start!=index->rows(4,std::array<W,2>{1,3}));
        CHECK(index->rows(2)!=index->rows(2,std::array<W,2>{1,3}));
        CHECK(index->rows(4,std::array<W,1>{1})==index->rows(4,std::array<W,2>{2,1}));
        rejected(index->rows(5),E::invalid_id);
        rejected(index->rows(4,std::array<W,2>{5,2}),E::invalid_id);
        rejected(index->rows(4,std::array<W,3>{1,1,1}),E::invalid_history);
    } else {
        const auto index=build();CHECK(index);
        for (W older=0;older<5;++older) for (W last=0;last<5;++last) for (W token=0;token<5;++token) {
            const auto result=index->rows(token,std::array{older,last});CHECK(result);
            for (std::size_t i=0;i<16;++i) {
                U expected=U{0}-token;
                expected^=U{17}*last;
                if (i>=8) expected^=U{37}*(last==2?2U:older);
                CHECK((*result)[i]==i*11+expected%11);
            }
        }
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,3,group); }

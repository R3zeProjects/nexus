#pragma once
#include "../numeric/fixture.hpp"

namespace ple_fixture {
using namespace sample;
inline Writer header(V change={},U base=0,bool project=false,bool gate=false,bool conv=false) {
    Writer w;
    const bool extra=project && (change=="scale" || change=="bias");
    w.put(W{0x46554747});w.put(W{3});
    w.put(conv?U{7}:gate?U{6}:project?(extra?U{4}:U{3}):U{1});
    w.put(conv?U{18}:gate?U{17}:project?U{16}:U{14});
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
    for (U i=0;i<count;++i) w.put(i==15 && change=="overlap"?U{0}:base+i*11);
    array("qwen4exp.ple.head_vocab_sizes",10,16);
    for (U i=0;i<16;++i)
        w.put(i!=15?U{11}:change=="empty"?U{0}:change=="overflow"?U{UINT64_MAX}:U{11});
    if (project) {
        number("qwen4exp.embedding_length",change=="width"?1024U:2048U);
        number("qwen4exp.hyper_connection.count",change=="hc"?3U:4U);
    }
    if (gate) {
        w.text("qwen4exp.attention.layer_norm_rms_epsilon");w.put(W{6});
        w.put(change=="epsilon"?1.0e-4F:1.0e-6F);
    }
    if (conv) number("qwen4exp.ple.conv_kernel",change=="conv_taps"?5U:4U);
    w.text(change=="table"?"other":"per_layer_token_embd.weight");
    w.put(W{2});w.put(U{128});w.put(base+176);w.put(W{7});w.put(U{0});
    if (project) {
        const U start=(base+176)*96;
        w.text(change=="key"?"other":"blk.1.ple_key.weight");
        w.put(W{2});w.put(U{2048});w.put(change=="shape"?U{8191}:U{8192});
        w.put(change=="type"?W{12}:W{13});w.put(start);
        w.text(change=="value"?"other":"blk.1.ple_value.weight");
        w.put(W{2});w.put(U{2048});w.put(U{2048});w.put(W{13});w.put(start+(change=="shape"?8191U:8192U)*(change=="type"?1152U:1408U));
        if (gate) {
            U at=start+10240*1408;
            for (V name:{"blk.1.ple_norm_key.weight","blk.1.ple_norm_query.weight","blk.1.ple_norm_conv.weight"}) {
                const bool last=name=="blk.1.ple_norm_conv.weight";
                w.text(last && change=="norm"?"other":name);
                w.put(W{1});w.put(last && change=="size"?U{8191}:U{8192});
                w.put(last && change=="f16"?W{1}:W{0});w.put(at);
                at+=8192*4;
            }
            if (conv) {
                w.text("blk.1.ple_conv1d.weight");w.put(W{2});w.put(U{4});w.put(U{8192});
                w.put(W{0});w.put(at);
            }
        }
        if (extra) {
            w.text(change=="scale"?"per_layer_token_embd.scale":"blk.1.ple_value.bias");
            w.put(W{1});w.put(U{1});w.put(W{0});w.put(start+10240*1408);
        }
    }
    w.align();
    return w;
}
} // namespace ple_fixture

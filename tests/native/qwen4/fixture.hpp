#pragma once

#include "../numeric/fixture.hpp"
#include "titan/qwen4.hpp"

#include <string>
#include <utility>

namespace q4fixture {
using namespace sample;
using namespace titan::qwen4::v1;

inline std::string glyph(unsigned value) {
    if (value<128) return std::string(1,static_cast<char>(value));
    const auto first=static_cast<unsigned char>(192U+(value>>6));
    const auto second=static_cast<unsigned char>(128U+(value&63U));
    return {std::bit_cast<char>(first),std::bit_cast<char>(second)};
}
struct Fixture final {
    std::vector<std::string> names;
    std::vector<std::int32_t> roles;
    std::vector<std::string> merges{"a b","ab c","xyz z"};
    V architecture="qwen4exp",model="gpt2",pre="qwen4";
    W pad=262,eos=264,ple_reset=265,kind=5;
    bool add_bos=false,add_eos=false,clean=false,unknown=false,missing_clean=false;
    Fixture() {
        unsigned extra=256;
        for (unsigned b=0;b<256;++b) {
            const bool escape=b<=32 || (b>=127 && b<=160) || b==173;
            add(glyph(escape ? extra++ : b),1);
        }
        for (V s:{"ab","abc","xyz","xyzz","aaaa","12"}) add(std::string(s),1);
        for (V s:{"<|endoftext|>","<|im_start|>","<|im_end|>","<think>","</think>","<t>","<t>!"})
            add(std::string(s),3);
        add("[PAD]",5);
    }
    void add(std::string word,std::int32_t role) {
        names.push_back(std::move(word));roles.push_back(role);
    }
    cc::Owner catalog() const {
        Writer w;
        w.put(W{0x46554747});w.put(W{3});w.put(U{1});w.put(U{12}+U(unknown)-U(missing_clean));
        auto text=[&](V key,V val){w.text(key);w.put(W{8});w.text(val);};
        auto number=[&](V key,W val){w.text(key);w.put(W{4});w.put(val);};
        auto flag=[&](V key,bool val){w.text(key);w.put(W{7});w.put(std::uint8_t(val));};
        auto array=[&](V key,W type,U n){w.text(key);w.put(W{9});w.put(type);w.put(n);};
        text("general.architecture",architecture);
        text("tokenizer.ggml.model",model);text("tokenizer.ggml.pre",pre);
        number("tokenizer.ggml.eos_token_id",eos);number("tokenizer.ggml.padding_token_id",pad);
        number("qwen4exp.ple.eos_token_id",ple_reset);
        flag("tokenizer.ggml.add_bos_token",add_bos);flag("tokenizer.ggml.add_eos_token",add_eos);
        if (!missing_clean) flag("tokenizer.ggml.clean_spaces",clean);
        if (unknown) flag("tokenizer.ggml.ignore_merges",false);
        array("tokenizer.ggml.tokens",8,names.size());for (const auto& word:names) w.text(word);
        array("tokenizer.ggml.token_type",kind,roles.size());for (auto role:roles) w.put(role);
        array("tokenizer.ggml.merges",8,merges.size());for (const auto& merge:merges) w.text(merge);
        w.text("sample");w.put(W{1});w.put(U{1});w.put(W{0});w.put(U{0});w.align();w.put(0.F);
        cc::Memory source(w.raw);auto model_result=cc::scan(source);CHECK(model_result);
        return std::move(*model_result);
    }
};
inline Owner standard() {
    auto owner=load(*Fixture{}.catalog());CHECK(owner);
    return std::move(*owner);
}
} // namespace q4fixture

#pragma once
#include "../numeric/fixture.hpp"
#include "titan/qwen2.hpp"

#include <string>
#include <utility>

namespace qfixture {
using namespace sample;
using namespace titan::qwen2::v1;
inline std::string byte_name(unsigned value) {
    if (value<128) return std::string(1,static_cast<char>(value));
    const auto first=static_cast<unsigned char>(192U+(value>>6));
    const auto second=static_cast<unsigned char>(128U+(value&63U));
    return {std::bit_cast<char>(first),std::bit_cast<char>(second)};
}
struct Fixture {
    std::vector<std::string> names;
    std::vector<std::int32_t> types;
    std::vector<std::string> merges{"b c","a b","a a","a bc","aa aa","aa a","' s","Ġ h","1 2","x 's"};
    V architecture="qwen2",model="gpt2",pre="qwen2";
    std::optional<V> chat_name="{{ this is opaque }}";
    W bos=266,eos=268,pad=266,kind=5;
    bool extra=false,wrong_flag=false,add_bos=false;
    void add(std::string word,std::int32_t type) {
        names.push_back(std::move(word));types.push_back(type);
    }
    Fixture() {
        unsigned spare=256;
        for (unsigned b=0;b<256;++b) {
            const bool escape=b<=32 || (b>=127 && b<=160) || b==173;
            add(byte_name(escape?spare++:b),1);
        }
        for (V word:{"bc","ab","aa","abc","aaaa","aaa","'s","Ġh","12","x's"}) add(std::string(word),1);
        add("<|endoftext|>",3);add("<|im_start|>",3);add("<|im_end|>",3);
        add("<tool_call>",4);add("[PAD]",5);add("<t>",4);add("<t>!",3);
    }
    cc::Owner catalog() const {
        Writer w;
        w.put(W{0x46554747});w.put(W{3});w.put(U{1});w.put(U{10}+U(extra)+U(chat_name.has_value()));
        auto text=[&](V key,V v){w.text(key);w.put(W{8});w.text(v);};
        auto number=[&](V key,W v){w.text(key);w.put(W{4});w.put(v);};
        auto array=[&](V key,W type,U n){w.text(key);w.put(W{9});w.put(type);w.put(n);};
        text("general.architecture",architecture);
        text("tokenizer.ggml.model",model);text("tokenizer.ggml.pre",pre);
        array("tokenizer.ggml.tokens",8,names.size());for (const auto& t:names) w.text(t);
        array("tokenizer.ggml.token_type",kind,types.size());for (auto t:types) w.put(t);
        array("tokenizer.ggml.merges",8,merges.size());for (const auto& pair:merges) w.text(pair);
        number("tokenizer.ggml.bos_token_id",bos);number("tokenizer.ggml.eos_token_id",eos);
        number("tokenizer.ggml.padding_token_id",pad);
        if (wrong_flag) number("tokenizer.ggml.add_bos_token",0);
        else { w.text("tokenizer.ggml.add_bos_token");w.put(W{7});w.put(std::uint8_t(add_bos)); }
        if (extra) text("tokenizer.ggml.vocab_extension","unknown");
        if (chat_name) text("tokenizer.chat_template",*chat_name);
        w.text("w");w.put(W{1});w.put(U{1});w.put(W{0});w.put(U{0});w.align();w.put(0.F);
        cc::Memory source(w.raw);auto result=cc::scan(source);CHECK(result);
        return std::move(*result);
    }
};
inline Owner standard() {
    auto v=load(*Fixture{}.catalog());CHECK(v);
    return std::move(*v);
}
} // namespace qfixture

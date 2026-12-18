#pragma once
#include "nexus_next/text.hpp"
#include "policy.hpp"
#include <llama.h>
#include <nlohmann/json.hpp>
#include <cstring>
#include <type_traits>
#define XXH_INLINE_ALL
#include "xxhash.h"
#undef XXH_INLINE_ALL

namespace nexus::next::bridge {
static_assert(std::is_same_v<llama_token,v1::Id>);
#ifdef NEXT_BITS
inline constexpr auto text_policy=v1::TextBuffer::small;
#else
inline constexpr auto text_policy=v1::TextBuffer::estimate;
#endif

inline bool qwen_arch(const llama_model* model) {
    char name[32]{};
    return model && llama_model_meta_val_str(model,"general.architecture",name,sizeof(name))==8 &&
        v1::is_qwen4({name,8});
}
inline std::uint64_t qwen_hash(std::string_view value) {
    if (value.size()!=v1::qwen_size) return 0;
    return XXH3_64bits(value.data(),value.size());
}
struct MessageInputs {
    const std::string* prompt{};
    const std::string* system{};
    const char* format{};
};
class NativeVocabulary final:public v1::VocabularyV1 {
    const llama_vocab* vocab_;
    std::optional<v1::TextTemplate> tmpl_;
    MessageInputs source_;
public:
    explicit NativeVocabulary(const llama_vocab* vocab,std::optional<v1::TextTemplate> meta={},
                              MessageInputs source={})
        :vocab_(vocab),tmpl_(meta),source_(source) {}
    v1::Id size() const override { return vocab_ ? llama_vocab_n_tokens(vocab_) : 0; }
    std::optional<v1::TextTemplate> chat_template() const override { return tmpl_; }
    v1::Id format(const v1::TextTemplate& t,std::string_view system,std::string_view user,
                  std::span<char> out) const override {
        // Only pass original terminated strings. Never treat an arbitrary slice as a C string.
        const auto bound=[](std::string_view view,const std::string* s) {
            return s && s->data()==view.data() && s->size()==view.size();
        };
        if (!bound(user,source_.prompt) || (!system.empty() && !bound(system,source_.system)) ||
            !source_.format || source_.format!=t.text.data() || !tmpl_ || tmpl_->text.size()!=t.text.size())
            throw std::invalid_argument("chat_template_failed");
        const llama_chat_message msgs[]={{"system",system.empty() ? "" : source_.system->c_str()},
                                          {"user",source_.prompt->c_str()}};
        const auto skip=static_cast<std::size_t>(system.empty());
        return llama_chat_apply_template(source_.format,msgs+skip,2-skip,true,out.data(),
                                         static_cast<v1::Id>(out.size()));
    }
    v1::Id tokenize(std::string_view text,v1::TextFlags mode,std::span<v1::Id> out) const override {
        return llama_tokenize(vocab_,text.data(),static_cast<v1::Id>(text.size()),out.data(),
                              static_cast<v1::Id>(out.size()),mode.add_special,mode.parse_special);
    }
    v1::Id piece(v1::Id id,std::span<char> out) const override {
        return llama_token_to_piece(vocab_,id,out.data(),static_cast<v1::Id>(out.size()),0,false);
    }
};

inline v1::TextIds encode_request(const llama_model* model,const llama_vocab* vocab,
                                  const nlohmann::json& request,v1::Id context) {
    const auto& prompt=request.at("prompt").get_ref<const std::string&>();
    if (prompt.empty() || prompt.find('\0')!=prompt.npos) throw std::invalid_argument("invalid_prompt");
    v1::TextRequest r{prompt,request.value("chat",false)};
    MessageInputs inputs{&prompt};
    if (request.contains("system")) {
        r.system=std::string_view{};
        if (r.chat) {
            inputs.system=&request.at("system").get_ref<const std::string&>();
            r.system=*inputs.system;
        }
    }
    std::optional<v1::TextTemplate> info;
    if (r.chat) {
        if (const char* tmpl=llama_model_chat_template(model,nullptr)) {
            inputs.format=tmpl;
            const bool is_qwen=qwen_arch(model);
            info=v1::TextTemplate{tmpl,is_qwen,is_qwen ? qwen_hash(tmpl) : 0};
        }
    }
    if (request.contains("reasoning_effort")) {
        r.effort=std::string_view{};
        if (info && info->qwen4)
            r.effort=request.at("reasoning_effort").get_ref<const std::string&>();
    }
    NativeVocabulary source{vocab,info,inputs};
    return v1::TextV1{source,text_policy}.encode(r,context);
}
inline void append_token(const llama_vocab* vocab,std::string& target,v1::Id id) {
    NativeVocabulary source{vocab};
    v1::TextV1{source,text_policy}.append(target,id);
}
} // namespace nexus::next::bridge

namespace nx {
inline bool qwen4exp_arch(const llama_model* model) {
    return ::nexus::next::bridge::qwen_arch(model);
}
inline bool qwen4_text_template(std::string_view value) {
    return ::nexus::next::v1::known_template(value.size(),::nexus::next::bridge::qwen_hash(value));
}
template<class Emit>
inline void qwen4_text_parts(std::string_view system,std::string_view user,const std::string& effort,Emit emit) {
    ::nexus::next::v1::qwen_parts(system,user,effort,emit);
}
inline Tokens qwen4_text(const llama_vocab* vocab,std::string_view tmpl,std::string_view system,
                         std::string_view user,const std::string& effort,int capacity) {
    namespace v1=::nexus::next::v1;
    namespace b=::nexus::next::bridge;
    if (!qwen4_text_template(tmpl)) throw std::invalid_argument("unsupported_qwen4_chat_template");
    if (user.empty() || user.find('\0')!=user.npos || system.find('\0')!=system.npos)
        throw std::invalid_argument("invalid_qwen4_message");
    b::NativeVocabulary source{vocab,v1::TextTemplate{tmpl,true,v1::qwen_tag}};
    return v1::TextV1{source,b::text_policy}.encode({user,true,system,effort},capacity);
}
} // namespace nx

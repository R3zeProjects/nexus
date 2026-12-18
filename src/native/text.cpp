#include "nexus_next/text.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace nexus::next::v1 {
namespace {
constexpr auto imax=std::numeric_limits<Id>::max();
[[noreturn]] void exceeded() { throw std::invalid_argument("context_exceeded"); }
[[noreturn]] void bad_id() { throw std::runtime_error("invalid_token"); }
void check_input(const TextRequest& r) {
    if (r.user.empty() || r.user.find('\0')!=r.user.npos) throw std::invalid_argument("invalid_prompt");
    if (r.chat) {
        if (r.system && r.system->find('\0')!=r.system->npos) throw std::invalid_argument("invalid_system");
    } else {
        if (r.effort) throw std::invalid_argument("reasoning_effort_requires_qwen4_chat");
        if (r.system) throw std::invalid_argument("system_requires_chat");
    }
}
}
Id initial_ids(TextBuffer policy,Id bytes,Id room) {
    if (bytes<0 || room<=0) exceeded();
    switch (policy) {
        case TextBuffer::estimate: return bytes>=room-16 ? room : bytes+16;
        case TextBuffer::small: return std::min<Id>(64,room);
    }
    throw std::invalid_argument("invalid_text_policy");
}
std::string qwen_header(std::string_view effort) {
    if (effort!="low" && effort!="high" && effort!="off" && effort!="xhigh")
        throw std::invalid_argument("invalid_reasoning_effort");
    std::string value="<|im_start|>system\nReasoning effort is set to ";
    value+=effort;
    value+=".<|im_end|>\n";
    return value;
}
TextV1::TextV1(const VocabularyV1& vocab,TextBuffer policy):vocab_(vocab),policy_(policy) {
    (void)initial_ids(policy_,1,1);
}
void TextV1::append_ids(TextIds& ids,std::string_view bytes,TextFlags mode,Id limit,Id dict) const {
    const std::size_t start=ids.size();
    if (limit<=0 || start>=static_cast<std::size_t>(limit) ||
        bytes.size()>static_cast<std::size_t>(imax)) exceeded();
    const auto left=limit-static_cast<Id>(start);
    const auto first=initial_ids(policy_,static_cast<Id>(bytes.size()),left);
    const auto fill=[&](Id n) {
        ids.resize(start+static_cast<std::size_t>(n));
        return vocab_.tokenize(bytes,mode,std::span<Id>{ids}.subspan(start));
    };
    const auto n=fill(first);
    if (n==0 || n>first || n < -left) exceeded();
    if (n<0) {
        if (-n<=first || fill(-n)!=-n) exceeded();
    } else {
        ids.resize(start+static_cast<std::size_t>(n));
    }
    for (auto id:std::span<const Id>{ids}.subspan(start)) if (id<0 || id>=dict) bad_id();
}
TextIds TextV1::encode(const TextRequest& r,Id context) const {
    check_input(r);
    const auto system=r.system.value_or("");
    const auto tmpl=r.chat ? vocab_.chat_template() : std::nullopt;
    if (r.chat && !tmpl) throw std::invalid_argument("missing_chat_template");
    if (tmpl && tmpl->qwen4) {
        if (!known_template(tmpl->text.size(),tmpl->fingerprint))
            throw std::invalid_argument("unsupported_qwen4_chat_template");
    } else if (r.effort) throw std::invalid_argument("reasoning_effort_requires_qwen4_chat");
    const auto dict=vocab_.size();
    if (dict<=0) bad_id();
    TextIds ids;
    if (!tmpl) append_ids(ids,r.user,{true,true},context,dict);
    else if (tmpl->qwen4) {
        qwen_parts(system,r.user,r.effort.value_or("high"),[&](std::string_view part,bool control) {
            append_ids(ids,part,{false,control},context,dict);
        });
    } else {
        const auto n=vocab_.format(*tmpl,system,r.user,{});
        if (n<=0 || n>static_cast<Id>(text_limit)) throw std::invalid_argument("unsupported_chat_template");
        std::string bytes(static_cast<std::size_t>(n)+1,'\0');
        if (vocab_.format(*tmpl,system,r.user,bytes)!=n) throw std::invalid_argument("chat_template_failed");
        bytes.resize(static_cast<std::size_t>(n));
        append_ids(ids,bytes,{true,true},context,dict);
    }
    return ids;
}
void TextV1::append(std::string& text,Id id) const {
    if (id<0 || id>=vocab_.size()) bad_id();
    std::array<char,192> buf;
    const auto n=vocab_.piece(id,buf);
    constexpr auto small=static_cast<Id>(buf.size());
    if (n>small || n < -piece_limit || (n<0 && n>=-small)) throw std::runtime_error("invalid_piece");
    if (n>=0) {
        text.append(buf.data(),static_cast<std::size_t>(n));
        return;
    }
    std::string tmp(static_cast<std::size_t>(-n),'\0');
    if (vocab_.piece(id,tmp)!=-n) throw std::runtime_error("piece_failed");
    text+=tmp;
}
} // namespace nexus::next::v1

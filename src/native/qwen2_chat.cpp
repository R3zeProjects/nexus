#include "titan/qwen2_chat.hpp"
#include "titan/tokenizer.hpp"

#include <new>
#include <utility>

namespace titan::qwen2::v1 {
namespace {
namespace cc=titan::catalog::v1;
using Formatted=std::expected<std::optional<View>,View>;

constexpr View start_marker="<|im_start|>", end_marker="<|im_end|>";
constexpr View role_system="system\n",role_user="user\n",role_assistant="assistant\n",newline="\n";
// Literal source-owned default for the one pinned Instruct template. Named
// chatml has no implied system role (matches the existing Titan formatter).
constexpr View default_system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

bool instruct_template(View text) noexcept {
    // Identification only, not integrity or executable template admission:
    // neither this text nor unknown metadata is ever evaluated.
    if (text.size()!=2509) return false;
    std::uint64_t tag=UINT64_C(14695981039346656037);
    for (char c:text) tag=(tag^static_cast<unsigned char>(c))*UINT64_C(1099511628211);
    return tag==UINT64_C(0xd855c6ee5492206f);
}
Formatted select(const cc::Catalog& catalog,std::optional<View> system) noexcept {
    const auto* field=catalog.find("tokenizer.chat_template");
    if (!field) return std::unexpected(View{"missing_chat_template"});
    if (field->type()==cc::Kind::string) {
        const auto value=field->at(0);
        if (value) if (const auto* text=std::get_if<View>(&*value)) {
            if (*text=="chatml") return system && !system->empty() ? system : std::nullopt;
            if (instruct_template(*text)) return std::optional<View>{system.value_or(default_system)};
        }
    }
    return std::unexpected(View{"unsupported_chat_template"});
}

struct Frame final {
    const Vocabulary& vocab;
    std::stop_token stop;
    Ids ids;
    void put(Id id) {
        if (ids.size()>=max_ids) throw View{"output_limit"};
        ids.push_back(id);
    }
    void literal(View prefix,View body={}) {
        // Keep role/newline/content contiguous between control tokens so BPE
        // matches framing the literal byte sequence, including whitespace.
        std::string text(prefix);
        if (!body.empty()) text.append(body);
        const auto tokens=vocab.encode(text,{Special::literal},stop);
        if (!tokens) throw reason(tokens.error());
        if (tokens->size()>max_ids-ids.size()) throw View{"output_limit"};
        ids.insert(ids.end(),tokens->begin(),tokens->end());
    }
    void role(View name,View content) {
        put(vocab.turn_start());
        literal(name,content);
        put(vocab.eos());
        literal(newline);
    }
};
} // namespace

ChatIds encode_chat(const cc::Catalog& catalog,const Vocabulary& vocab,View prompt,
                    std::optional<View> system,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(View{"cancelled"});
    if (prompt.size()>max_input || (system && system->size()>max_input))
        return std::unexpected(View{"input_limit"});
    if (prompt.empty() || prompt.find('\0')!=View::npos)
        return std::unexpected(View{"invalid_prompt"});
    if (system && system->find('\0')!=View::npos) return std::unexpected(View{"invalid_system"});
    if (!titan::tokenizer::v1::utf8_valid(prompt) || (system && !titan::tokenizer::v1::utf8_valid(*system)))
        return std::unexpected(View{"invalid_utf8"});
    const auto selected=select(catalog,system);
    if (!selected) return std::unexpected(selected.error());
    const auto& content=*selected;
    const auto overhead=2*start_marker.size()+end_marker.size()+role_user.size()+
                        newline.size()+role_assistant.size();
    const auto extra=content ? start_marker.size()+role_system.size()+content->size()+
                               end_marker.size()+newline.size() : 0U;
    if (overhead+extra>max_input-prompt.size()) return std::unexpected(View{"input_limit"});
    try {
        Frame frame{vocab,stop,{}};
        if (content) frame.role(role_system,*content);
        frame.role(role_user,prompt);
        frame.put(vocab.turn_start());
        frame.literal(role_assistant);
        if (stop.stop_requested()) return std::unexpected(View{"cancelled"});
        return std::move(frame.ids);
    } catch (View error) { return std::unexpected(error); }
      catch (const std::bad_alloc&) { return std::unexpected(View{"allocation_failed"}); }
      catch (...) { return std::unexpected(View{"internal_error"}); }
}
} // namespace titan::qwen2::v1

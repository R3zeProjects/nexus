#pragma once

// Text-only, one optional system turn + one user turn. Never evaluate arbitrary
// GGUF templates. This format is shared by the Nexus and reference drivers.
#include "policy.hpp"
#include <llama.h>
#include <cstring>
#include <stdexcept>
#include <string_view>
#define XXH_INLINE_ALL
#include "../../vendor/hash/xxhash/xxhash.h"
#undef XXH_INLINE_ALL

namespace nx {
inline bool qwen4exp_arch(const llama_model * model) {
    char arch[32]{};
    return llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) == 8 &&
           std::strcmp(arch, "qwen4exp") == 0;
}

inline bool qwen4_text_template(std::string_view tmpl) {
    // Identification only, not a model integrity check. Pin the GGUF's
    // tokenizer.chat_template bytes, not a filename or '<|im_start|>' alone.
    return tmpl.size() == 11670 &&
           XXH3_64bits(tmpl.data(), tmpl.size()) == UINT64_C(4328588010506966378);
}

template <class Emit>
inline void qwen4_text_parts(std::string_view system, std::string_view user,
                             const std::string & effort, Emit emit) {
    if (effort != "high" && effort != "off" && effort != "low" && effort != "xhigh")
        throw std::invalid_argument("invalid_reasoning_effort");
    if (user.empty() || user.find('\0') != user.npos || system.find('\0') != system.npos)
        throw std::invalid_argument("invalid_qwen4_message");
    size_t remaining = 1u << 21;
    auto part = [&](std::string_view text, bool control) {
        if (text.size() > remaining) throw std::invalid_argument("chat_template_too_large");
        remaining -= text.size();
        emit(text, control);
    };
    part("<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n", true);
    if (!system.empty()) {
        part("<|im_start|>system\n", true);
        part(system, false);
        part("<|im_end|>\n", true);
    }
    part("<|im_start|>user\n", true);
    part(user, false);
    part("<|im_end|>\n<|im_start|>assistant\n<think>", true);
    if (effort == "off") part("</think>", true);
}

inline Tokens qwen4_text(const llama_vocab * vocab, std::string_view tmpl,
                         std::string_view system, std::string_view user,
                         const std::string & effort, int capacity) {
    if (!qwen4_text_template(tmpl)) throw std::invalid_argument("unsupported_qwen4_chat_template");
    Tokens ids;
    qwen4_text_parts(system, user, effort, [&](std::string_view text, bool control) {
        if (capacity <= 0 || ids.size() >= size_t(capacity)) throw std::invalid_argument("context_exceeded");
        const auto start = ids.size();
        const int room = capacity - int(start);
        ids.resize(start + std::min<size_t>(room, text.size() + 16));
        // Qwen4Exp's text encoder never interprets special-looking user data
        // as a control token. No per-segment BOS/EOS. Only fixed framing can
        // emit those ids, including the model's generation prefix.
        auto append = [&] {
            return llama_tokenize(vocab, text.data(), int(text.size()), ids.data() + start,
                                  int(ids.size() - start), false, control);
        };
        auto n = append();
        if (n < 0 && n >= -room) {
            ids.resize(start + size_t(-n));
            n = append();
        }
        if (n <= 0 || n > room) throw std::invalid_argument("context_exceeded");
        ids.resize(start + size_t(n));
    });
    return ids;
}
} // namespace nx

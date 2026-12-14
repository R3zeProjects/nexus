#pragma once
#include "text.hpp"
#include <stdexcept>

namespace nexus::next::v1 {
template<class Emit>
void qwen_parts(std::string_view system,std::string_view user,std::string_view effort,Emit&& emit) {
    const auto intro=qwen_header(effort);
    if (user.empty() || user.find('\0')!=user.npos || system.find('\0')!=system.npos)
        throw std::invalid_argument("invalid_qwen4_message");
    // Run the same frame through validation first. No exposed partial frame on oversize.
    const auto walk=[&](auto&& visit) {
        visit(intro,true);
        if (!system.empty()) {
            visit("<|im_start|>system\n",true);
            visit(system,false);
            visit("<|im_end|>\n",true);
        }
        visit("<|im_start|>user\n",true);
        visit(user,false);
        visit("<|im_end|>\n<|im_start|>assistant\n<think>",true);
        if (effort=="off") visit("</think>",true);
    };
    auto left=text_limit;
    walk([&](std::string_view value,bool) {
        if (value.size()>left) throw std::invalid_argument("chat_template_too_large");
        left-=value.size();
    });
    walk(emit);
}
} // namespace nexus::next::v1

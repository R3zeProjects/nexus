#pragma once
#include "titan/completion.hpp"

#include <bit>
#include <optional>
#include <string>

namespace titan::plain_json {
using View=std::string_view;
using Count=std::uint64_t;

inline void number(std::string& frame,View name,Count n) {
    frame.append(",\"").append(name).append("\":").append(std::to_string(n));
}
/// Only pass validated UTF-8 or closed protocol literals.
inline void quoted(std::string& frame,View text) {
    constexpr View digits="0123456789abcdef";
    frame.push_back('"');
    for (char c:text) {
        const auto b=static_cast<unsigned char>(c);
        if (b<32 || b==127) {
            frame.append("\\u00").push_back(digits[b>>4]);
            frame.push_back(digits[b&15U]);
        } else {
            if (c=='"' || c=='\\') frame.push_back('\\');
            frame.push_back(c);
        }
    }
    frame.push_back('"');
}
inline void generation(std::string& frame,const completion::v1::Reply& reply,std::optional<Count> peak={}) {
    number(frame,"input_tokens",reply.input_tokens);
    number(frame,"generated_tokens",reply.answer_state==completion::v1::Disposition::hit ? 0 : reply.ids.size());
    number(frame,"kv_bytes",reply.kv_bytes);
    number(frame,"workspace_bound_bytes",reply.workspace_bound_bytes);
    if (peak) {
        number(frame,"peak_payload_bytes",*peak);
        number(frame,"live_payload_bytes",0);
    }
    frame.append(",\"finish_reason\":\"").append(reply.stopped ? "stop" : "length").push_back('"');
    frame.append(",\"token_ids\":[");
    for (Count i=0;i<reply.ids.size();++i) {
        if (i) frame.push_back(',');
        frame.append(std::to_string(reply.ids[i]));
    }
    frame.append("],\"output\":");
    quoted(frame,reply.output);
}
} // namespace titan::plain_json

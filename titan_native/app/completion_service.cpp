#include "titan/completion_service.hpp"
#include "titan/completion.hpp"
#include "nexus_next/wire.hpp"

#include <bit>
#include <charconv>
#include <string>

namespace titan::completion::v1 {
namespace {
namespace wire=nexus::next::v1::wire;

int reject(std::streambuf& out,View why) {
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    wire::publish(out,frame);
    return why=="internal_error" ? 5 : 6;
}
void number(std::string& frame,View name,Count n) {
    frame.append(",\"").append(name).append("\":").append(std::to_string(n));
}
void quoted(std::string& frame,View text) {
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
void publish(std::streambuf& out,const Reply& reply,Count peak) {
    std::string frame{R"({"event":"result","protocol":"titan-plain/1","scope":"plain_text_only","backend":"cpu","generation":true)"};
    number(frame,"input_tokens",reply.input_tokens);
    number(frame,"generated_tokens",reply.ids.size());
    number(frame,"kv_bytes",reply.kv_bytes);
    number(frame,"workspace_bound_bytes",reply.workspace_bound_bytes);
    number(frame,"peak_payload_bytes",peak);
    number(frame,"live_payload_bytes",0);
    frame.append(",\"finish_reason\":\"").append(reply.stopped ? "stop" : "length").push_back('"');
    frame.append(",\"token_ids\":[");
    for (Count i=0;i<reply.ids.size();++i) {
        if (i) frame.push_back(',');
        frame.append(std::to_string(reply.ids[i]));
    }
    frame.append("],\"output\":");
    quoted(frame,reply.output);
    frame.push_back('}');
    wire::publish(out,frame);
}
} // namespace

int once(std::FILE* in,std::streambuf& out,View path,View count) {
    Token steps=0;
    const auto* end=count.data()+count.size();
    const auto [p,ec]=std::from_chars(count.data(),end,steps);
    if (ec!=std::errc{} || p!=end || !steps || steps>cpu::max_steps || count.front()=='0') {
        wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    if (!in) throw wire::Closed::input;
    std::string text;
    for (;;) {
        const int next=std::fgetc(in);
        if (next==EOF) {
            if (std::ferror(in)) throw wire::Closed::input;
            break;
        }
        if (text.size()==tok::max_input) return reject(out,tok::reason(tok::Error::input_limit));
        text.push_back(std::bit_cast<char>(static_cast<unsigned char>(next)));
    }
    const auto valid=validate_input(text);
    if (!valid) return reject(out,tok::reason(valid.error()));
    cpu::wt::Options opts{};
    opts.windows=1;
    auto file=cpu::wt::Store::open(path,opts);
    if (!file) return reject(out,cpu::wt::reason(file.error()));
    const auto answer=generate(*file,text,steps);
    const auto metrics=file->stats();
    file->reset();
    if (metrics.slots || metrics.live || metrics.peak>opts.bytes) return reject(out,"internal_error");
    if (!answer) return reject(out,reason(answer.error()));
    publish(out,*answer,metrics.peak);
    return 0;
}
} // namespace titan::completion::v1

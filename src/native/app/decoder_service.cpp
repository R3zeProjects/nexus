#include "titan/decoder_service.hpp"
#include "titan/decoder.hpp"
#include "nexus_next/wire.hpp"

#include <array>
#include <charconv>
#include <string>

namespace titan::decoder::v1 {
namespace {
namespace wire=nexus::next::v1::wire;

bool number(View arg,Token& value) noexcept {
    if (arg.empty() || arg.size()>10 || (arg.size()>1 && arg.front()=='0')) return false;
    const auto* end=arg.data()+arg.size();
    const auto [pos,error]=std::from_chars(arg.data(),end,value,10);
    return pos==end && error==std::errc{};
}
struct Request final {
    std::array<Token,max_context> ids{};
    Count size{};
    Token steps{};

    bool parse(View text,View n) noexcept {
        if (!number(n,steps) || !steps || steps>max_steps) return false;
        for (;;) {
            const auto sep=text.find(',');
            if (size>=ids.size() || !number(text.substr(0,sep),ids[size])) return false;
            ++size;
            if (sep==View::npos) return true;
            text.remove_prefix(sep+1);
        }
    }
};

int error(std::streambuf& out,View why) {
    // All reasons are from closed vocabularies, never model data or input text.
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    wire::publish(out,frame);
    return why=="internal_error" ? 5 : 6;
}

void field(std::string& frame,View name,Count value) {
    frame.append(",\"").append(name).append("\":").append(std::to_string(value));
}

void publish(std::streambuf& out,Count input_tokens,const Reply& answer,Count peak) {
    std::string frame{R"({"event":"decoded","protocol":"titan-ids/1","scope":"token_ids_only","backend":"cpu","generation":true)"};
    field(frame,"input_tokens",input_tokens);
    field(frame,"steps",answer.ids.size());
    field(frame,"vocab",answer.logits.size());
    field(frame,"kv_bytes",answer.kv_bytes);
    field(frame,"workspace_bound_bytes",answer.workspace_bound_bytes);
    field(frame,"peak_payload_bytes",peak);
    field(frame,"live_payload_bytes",0);
    frame.append(",\"ids\":[");
    for (Count i=0;i<answer.ids.size();++i) {
        if (i) frame.push_back(',');
        frame.append(std::to_string(answer.ids[i]));
    }
    frame.append("]}");
    wire::publish(out,frame);
}
} // namespace

int once(std::streambuf& out,View path,View ids,View steps) {
    Request request;
    if (!request.parse(ids,steps)) {
        wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    wt::Options options{};
    options.windows=1;
    auto store=wt::Store::open(path,options);
    if (!store) return error(out,wt::reason(store.error()));
    const auto answer=run(*store,Prompt(request.ids).first(request.size),request.steps);
    const auto stats=store->stats();
    store->reset();
    if (stats.slots || stats.live || stats.peak>options.bytes) return error(out,"internal_error");
    if (!answer) return error(out,reason(answer.error()));
    publish(out,request.size,*answer,stats.peak);
    return 0;
}
} // namespace titan::decoder::v1

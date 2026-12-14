#include "titan/resident_service.hpp"
#include "titan/session_frame.hpp"
#include "titan/prepared.hpp"
#include "plain_json.hpp"

#include <string>
#include <utility>

namespace titan::service::v1 {
namespace {
namespace wire=nexus::next::v1::wire;
namespace api=titan::completion::v1;
namespace json=titan::plain_json;
using Buffer=std::streambuf;

void identify(std::string& frame,const Id& id) {
    if (std::holds_alternative<std::monostate>(id)) return;
    frame.append(",\"id\":");
    if (const auto* text=std::get_if<std::string>(&id)) json::quoted(frame,*text);
    else if (const auto* value=std::get_if<Count>(&id)) frame.append(std::to_string(*value));
    else frame.append(std::to_string(std::get<std::int64_t>(id)));
}
void reject(Buffer& target,View why,const Id& id={}) {
    std::string frame{R"({"event":"error","reason":)"};
    json::quoted(frame,why);
    identify(frame,id);
    frame.push_back('}');
    wire::publish(target,frame);
}
int failed(Buffer& target,View why) {
    std::string frame{R"({"event":"fatal","reason":)"};
    json::quoted(frame,why);
    frame.push_back('}');
    wire::publish(target,frame);
    return why=="internal_error" ? 5 : 6;
}
std::string event(View name,const Id& id,Counters tick,api::Snapshot info) {
    std::string frame{R"({"event":)"};
    json::quoted(frame,name);
    frame.append(R"(,"protocol":"titan-session/1","scope":"resident_plain_text","backend":"cpu")");
    identify(frame,id);
    json::number(frame,"epoch",tick.epoch);
    json::number(frame,"completed",tick.completed);
    json::number(frame,"peak_payload_bytes",info.payload.peak);
    json::number(frame,"live_payload_bytes",info.payload.live);
    return frame;
}
void begin(Buffer& out,View mode,api::Snapshot info) {
    auto frame=event("ready",{},{},info);
    frame.append(R"(,"profile":)");
    json::quoted(frame,mode);
    frame.append(R"(,"preflight":"bos_forward","history":false,"cross_request_kv":false,"stream":false,"cancellation":false)");
    json::number(frame,"context",info.context);
    json::number(frame,"vocabulary",info.vocabulary);
    frame.push_back('}');
    wire::publish(out,frame);
}

/// The channel never retries a partial write. Keep clock updates after the flush.
template<wire::ReaderV1 Reader,route::RouteV1 Route>
int loop(Buffer& in,Buffer& out,api::Prepared& model,View profile) {
    begin(out,profile,model.snapshot());
    Counters tick;
    std::string line;
    for (;;) {
        const auto kind=Reader::next(in,line);
        if (kind==wire::Frame::end) return 0;
        if (kind==wire::Frame::oversized) {
            reject(out,reason(Error::line_too_large));
            continue;
        }
        auto request=parse(line);
        if (!request) {
            reject(out,reason(request.error()));
            if (request.error()==Error::internal_error) return 5;
            continue;
        }
        const auto& id=request->id;
        const auto action=admit<Route>(*request);
        if (!action) { reject(out,reason(action.error()),id);continue; }
        if (*action==Action::quit) return 0;
        const auto next=advance(tick,*action);
        if (!next) { reject(out,reason(next.error()),id);continue; }
        std::string frame;
        if (*action==Action::generate) {
            const auto reply=model.answer(*request->prompt,static_cast<api::Token>(*request->steps));
            const auto observed=model.snapshot();
            if (!reply) {
                const auto why=api::reason(reply.error());
                reject(out,why,id);
                if (observed.phase==api::Phase::retired) return why=="internal_error" ? 5 : 6;
                continue;
            }
            frame=event("result",id,*next,observed);
            frame.append(R"(,"generation":true)");
            json::generation(frame,*reply);
        } else {
            frame=event(*action==Action::status ? "status" : "reset",id,*next,model.snapshot());
        }
        frame.push_back('}');
        wire::publish(out,frame);
        tick=*next;
    }
}
} // namespace

int serve(Buffer& in,Buffer& out,View path,Profile profile) {
    if (profile!=Profile::direct && profile!=Profile::staged) return failed(out,"internal_error");
    namespace wt=api::cpu::wt;
    auto file=wt::Store::open(path,wt::Options{wt::default_bytes,1});
    if (!file) return failed(out,wt::reason(file.error()));
    auto loaded=api::prepare(std::move(*file));
    if (!loaded) return failed(out,api::reason(loaded.error()));
    if (profile==Profile::direct)
        return loop<wire::Direct,route::Scan>(in,out,**loaded,"direct");
    return loop<wire::Staged,route::ByLength>(in,out,**loaded,"staged");
}
} // namespace titan::service::v1

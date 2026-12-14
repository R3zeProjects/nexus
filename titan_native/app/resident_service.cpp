#include "titan/resident_service.hpp"
#include "titan/session_frame.hpp"
#include "titan/prepared.hpp"
#include "titan/watch.hpp"
#include "plain_json.hpp"

#include <new>
#include <string>
#include <utility>

namespace titan::service::v1 {
namespace {
namespace wire=nexus::next::v1::wire;
namespace api=titan::completion::v1;
namespace json=titan::plain_json;
namespace live=titan::live::v1;
using Buffer=std::streambuf;
struct Dialect final { View profile; live::Channel* channel; }; // nullptr selects v1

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
std::string event(View name,const Id& id,Counters tick,api::Snapshot info,Dialect mode) {
    std::string frame{R"({"event":)"};
    json::quoted(frame,name);
    frame.append(mode.channel ? R"(,"protocol":"titan-session/2")" : R"(,"protocol":"titan-session/1")");
    frame.append(R"(,"scope":"resident_plain_text","backend":"cpu")");
    identify(frame,id);
    json::number(frame,"epoch",tick.epoch);
    json::number(frame,"completed",tick.completed);
    json::number(frame,"peak_payload_bytes",info.payload.peak);
    json::number(frame,"live_payload_bytes",info.payload.live);
    return frame;
}
void begin(Buffer& out,Dialect mode,api::Snapshot info) {
    auto frame=event("ready",{},{},info,mode);
    frame.append(R"(,"profile":)");
    json::quoted(frame,mode.profile);
    frame.append(R"(,"preflight":"bos_forward","history":false,"cross_request_kv":false)");
    if (mode.channel) {
        frame.append(R"(,"stream":true,"deadline":true,"cancellation":)");
        frame.append(mode.channel->has_marker() ? "true" : "false");
    } else frame.append(R"(,"stream":false,"cancellation":false)");
    json::number(frame,"context",info.context);
    json::number(frame,"vocabulary",info.vocabulary);
    frame.push_back('}');
    wire::publish(out,frame);
}

/// One nonempty piece per provisional frame. A closed transport is terminal,
/// not a failed generation that could safely be retried on the same channel.
class Deltas final : public api::ByteSinkV1 {
    Buffer& target_;
    const Id& id_;
public:
    std::optional<wire::Closed> closed{};
    View fault{};
    Deltas(Buffer& target,const Id& id) noexcept : target_(target),id_(id) {}
    bool append(View part) noexcept override {
        try {
            std::string frame{R"({"event":"delta","bytes":[)"};
            for (char c:part) {
                if (frame.back()!='[') frame.push_back(',');
                frame.append(std::to_string(static_cast<unsigned char>(c)));
            }
            frame.push_back(']');
            identify(frame,id_);
            frame.push_back('}');
            wire::publish(target_,frame);
            return true;
        } catch (wire::Closed why) { closed=why; }
          catch (const std::bad_alloc&) { fault="allocation_failed"; }
          catch (...) { closed=wire::Closed::output; }
        return false;
    }
};

std::expected<api::Reply,View> generate(api::Prepared& model,const Request& request,
                                       Buffer& out,live::Channel* channel) {
    const auto n=static_cast<api::Token>(*request.steps);
    if (!channel) {
        auto reply=model.answer(*request.prompt,n);
        if (!reply) return std::unexpected(api::reason(reply.error()));
        return std::move(*reply);
    }
    auto run=live::Watch::start(*channel,channel->has_marker(),request.flags.timeout_ms);
    if (!run) return std::unexpected(live::g::message(run.error()));
    Deltas sink(out,request.id);
    const auto stop=(*run)->token();
    auto answer=request.flags.stream ? model.stream(*request.prompt,n,sink,stop)
                                     : model.answer(*request.prompt,n,stop);
    const auto reason=(*run)->finish();
    if (sink.closed) throw *sink.closed;
    if (!answer && model.snapshot().phase==api::Phase::retired)
        return std::unexpected(api::reason(answer.error()));
    if (!sink.fault.empty()) return std::unexpected(sink.fault);
    if (reason!=live::g::Reason::ok) return std::unexpected(live::g::message(reason));
    if (!answer) return std::unexpected(api::reason(answer.error()));
    return std::move(*answer);
}

/// The channel never retries a partial write. Keep clock updates after the flush.
template<wire::ReaderV1 Reader,route::RouteV1 Route>
int loop(Buffer& in,Buffer& out,api::Prepared& model,Dialect mode) {
    begin(out,mode,model.snapshot());
    Counters tick;
    std::string line;
    for (;;) {
        const auto kind=Reader::next(in,line);
        if (kind==wire::Frame::end) return 0;
        if (kind==wire::Frame::oversized) {
            reject(out,reason(Error::line_too_large));
            continue;
        }
        auto request=mode.channel ? parse_live(line) : parse(line);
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
            const auto reply=generate(model,*request,out,mode.channel);
            const auto observed=model.snapshot();
            if (!reply) {
                const auto why=reply.error();
                reject(out,why,id);
                if (observed.phase==api::Phase::retired) return why=="internal_error" ? 5 : 6;
                continue;
            }
            frame=event("result",id,*next,observed,mode);
            frame.append(R"(,"generation":true)");
            json::generation(frame,*reply);
        } else {
            frame=event(*action==Action::status ? "status" : "reset",id,*next,model.snapshot(),mode);
        }
        frame.push_back('}');
        wire::publish(out,frame);
        tick=*next;
    }
}
int start(Buffer& in,Buffer& out,View path,Profile profile,live::Channel* channel) {
    if (profile!=Profile::direct && profile!=Profile::staged) return failed(out,"internal_error");
    namespace wt=api::cpu::wt;
    auto file=wt::Store::open(path,wt::Options{wt::default_bytes,1});
    if (!file) return failed(out,wt::reason(file.error()));
    auto loaded=api::prepare(std::move(*file));
    if (!loaded) return failed(out,api::reason(loaded.error()));
    if (profile==Profile::direct)
        return loop<wire::Direct,route::Scan>(in,out,**loaded,{"direct",channel});
    return loop<wire::Staged,route::ByLength>(in,out,**loaded,{"staged",channel});
}
} // namespace

int serve(Buffer& in,Buffer& out,View path,Profile profile) {
    return start(in,out,path,profile,nullptr);
}
int serve_live(Buffer& in,Buffer& out,View path,Profile profile,std::optional<View> marker) {
    auto channel=live::Channel::open(marker);
    if (!channel) return failed(out,live::g::message(channel.error()));
    return start(in,out,path,profile,channel->get());
}
} // namespace titan::service::v1

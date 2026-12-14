#include "titan/resident_service.hpp"
#include "titan/session_frame.hpp"
#include "titan/prepared.hpp"
#include "titan/watch.hpp"
#include "plain_json.hpp"

#include <chrono>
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
using JournalOptions=std::optional<api::cpu::Checkpoints>;
using CacheOptions=std::optional<api::AnswerOptions>;
struct Dialect final {
    View profile;
    live::Channel* channel; // nullptr selects v1
    bool prefix=false;
    JournalOptions journal{};
    bool delta=false;
    CacheOptions answers{};
    std::optional<titan::chat::v1::Plan> turns{};
};

View disposition(api::Disposition result) noexcept {
    using M=api::Disposition;
    switch(result) {
    case M::hit: return "hit";
    case M::stored: return "stored";
    case M::empty: return "empty";
    case M::no_space: return "no_space";
    case M::no_memory: return "no_memory";
    case M::bypassed: return "bypassed";
    }
    return "internal_error";
}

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
    if (mode.turns) frame.append(R"(,"protocol":"titan-session/7")");
    else if (mode.answers) frame.append(R"(,"protocol":"titan-session/6")");
    else if (mode.delta) frame.append(R"(,"protocol":"titan-session/5")");
    else if (mode.journal) frame.append(R"(,"protocol":"titan-session/4")");
    else if (mode.prefix) frame.append(R"(,"protocol":"titan-session/3")");
    else frame.append(mode.channel ? R"(,"protocol":"titan-session/2")" : R"(,"protocol":"titan-session/1")");
    if (mode.turns) frame.append(R"(,"scope":"resident_single_turn","backend":"cpu")");
    else frame.append(R"(,"scope":"resident_plain_text","backend":"cpu")");
    identify(frame,id);
    json::number(frame,"epoch",tick.epoch);
    json::number(frame,"completed",tick.completed);
    json::number(frame,"peak_payload_bytes",info.payload.peak);
    json::number(frame,"live_payload_bytes",info.payload.live);
    if (mode.answers) {
        json::number(frame,"answer_count",info.answers.count);
        json::number(frame,"answer_bytes",info.answers.bytes);
        json::number(frame,"answer_capacity_bytes",info.answers.capacity);
    }
    if (mode.prefix) {
        json::number(frame,"retained_tokens",info.prefix.tokens);
        json::number(frame,"retained_kv_bytes",info.prefix.bytes);
    }
    if (mode.journal) {
        json::number(frame,"snapshots",info.checkpoints.count);
        json::number(frame,"snapshot_bytes",info.checkpoints.bytes);
        json::number(frame,"latest_snapshot_tokens",info.checkpoints.latest);
    }
    return frame;
}
void begin(Buffer& out,Dialect mode,api::Snapshot info) {
    auto frame=event("ready",{},{},info,mode);
    frame.append(R"(,"profile":)");
    json::quoted(frame,mode.profile);
    if (mode.turns) {
        using Status=titan::chat::v1::Status;
        const auto state=mode.turns->status();
        frame.append(R"(,"chat_template":)");
        if (state==Status::ready) json::quoted(frame,mode.turns->name());
        else frame.append("null");
        frame.append(R"(,"chat_status":)");
        json::quoted(frame,state==Status::ready ? "ready" : state==Status::missing ? "missing" : "unsupported");
    }
    frame.append(R"(,"preflight":"bos_forward","history":false,"cross_request_kv":)");
    frame.append(mode.prefix ? "true" : "false");
    if (mode.answers) {
        json::number(frame,"answer_budget_bytes",mode.answers->bytes);
        json::number(frame,"answer_index_bytes",info.answer_index);
        json::number(frame,"answer_ttl_ms",mode.answers->ttl_ms);
        if (!mode.journal) frame.append(R"(,"snapshot_codec":"none")");
    }
    if (mode.prefix) {
        json::number(frame,"session_bytes",info.prefix.budget);
        json::number(frame,"prefix_index_bytes",info.prefix.index);
    }
    if (mode.journal) {
        frame.append(mode.delta ? R"(,"snapshot_codec":"delta","checkpoint_decode":)"
                                : R"(,"snapshot_codec":"raw","checkpoint_decode":)");
        frame.append(mode.journal->decode ? "true" : "false");
        json::number(frame,"snapshot_index_bytes",info.checkpoint_index);
        json::number(frame,"snapshot_budget_bytes",mode.journal->bytes);
        json::number(frame,"slots",mode.journal->slots);
        json::number(frame,"stride",mode.journal->stride);
    }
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
                                       Buffer& out,Dialect mode) {
    auto* channel=mode.channel;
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
    const api::Continuation policy{request.flags.stream ? &sink : nullptr,
                                    request.flags.reuse,request.flags.restore_only,
                                    request.flags.space,request.flags.cache};
    auto answer=mode.turns ? model.turn({*request.prompt,request.flags.chat,request.flags.system,
                                        request.flags.effort},n,policy,stop)
                : (mode.journal || mode.answers) ? model.continue_from(*request.prompt,n,policy,stop)
                : request.flags.stream ? model.stream(*request.prompt,n,sink,stop)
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

std::expected<std::string,View> audit(api::Prepared& model,const Request& request,
                                      Dialect mode,Counters tick) {
    if (!mode.delta || !mode.channel) return std::unexpected("internal_error");
    auto& channel=*mode.channel;
    auto run=live::Watch::start(channel,channel.has_marker(),request.flags.timeout_ms);
    if (!run) return std::unexpected(live::g::message(run.error()));
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    const auto report=model.audit_snapshots((*run)->token());
    const auto elapsed=std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now()-start);
    const auto outcome=(*run)->finish();
    const auto observed=model.snapshot();
    if (!report && observed.phase==api::Phase::retired)
        return std::unexpected(api::reason(report.error()));
    if (outcome!=live::g::Reason::ok) return std::unexpected(live::g::message(outcome));
    if (!report) return std::unexpected(api::reason(report.error()));
    auto frame=event("audit",request.id,tick,observed,mode);
    json::number(frame,"verified",report->verified);
    json::number(frame,"verified_bytes",report->verified_bytes);
    json::number(frame,"snapshot_full_raw_bytes",report->verified_bytes);
    json::number(frame,"snapshot_latest_bytes",report->latest_bytes);
    json::number(frame,"snapshot_older_tail_bytes",0);
    json::number(frame,"snapshot_last_logical_increment",report->increment_bytes);
    json::number(frame,"scratch_bytes",0);
    json::number(frame,"elapsed_ms",static_cast<Count>(elapsed.count()));
    return frame;
}

/// The channel never retries a partial write. Keep clock updates after the flush.
template<wire::ReaderV1 Reader,route::RouteV1 Route>
int loop(Buffer& in,Buffer& out,api::Prepared& model,Dialect mode) {
    begin(out,mode,model.snapshot());
    // This loop is the only writer. A retired owner already discarded all rows.
    const auto refuse=[&](View why,const Id& key={}) {
        if (mode.prefix) (void)model.forget();
        reject(out,why,key);
    };
    Counters tick;
    std::string line;
    for (;;) {
        const auto kind=Reader::next(in,line);
        if (kind==wire::Frame::end) return 0;
        if (kind==wire::Frame::oversized) {
            refuse(reason(Error::line_too_large));
            continue;
        }
        auto request=mode.turns ? parse_turn(line,{mode.prefix,mode.journal.has_value(),
                                                    mode.delta,mode.answers.has_value()}) :
                     mode.answers ? parse_answers(line,mode.journal.has_value(),mode.delta) :
                     mode.delta ? parse_delta(line) :
                     mode.journal ? parse_checkpoints(line) : mode.prefix ? parse_prefix(line)
                                   : mode.channel ? parse_live(line) : parse(line);
        if (!request) {
            refuse(reason(request.error()));
            if (request.error()==Error::internal_error) return 5;
            continue;
        }
        const auto& id=request->id;
        const auto action=admit<Route>(*request);
        if (!action) { refuse(reason(action.error()),id);continue; }
        if (*action==Action::quit) return 0;
        const auto next=advance(tick,*action);
        if (!next) { refuse(reason(next.error()),id);continue; }
        const bool reset=*action==Action::reset || request->flags.reset ||
                         (!mode.answers && !request->flags.reuse);
        if (mode.prefix && reset && !model.forget()) return failed(out,"internal_error");
        std::string frame;
        if (*action==Action::audit) {
            auto checked=audit(model,*request,mode,*next);
            if (!checked) {
                const auto why=checked.error();
                refuse(why,id);
                if (model.snapshot().phase==api::Phase::retired) return why=="internal_error" ? 5 : 6;
                continue;
            }
            frame=std::move(*checked);
        } else if (*action==Action::generate) {
            const auto reply=generate(model,*request,out,mode);
            if (mode.prefix && !mode.answers && reply && !request->flags.reuse && !model.forget())
                return failed(out,"internal_error");
            const auto observed=model.snapshot();
            if (!reply) {
                const auto why=reply.error();
                refuse(why,id);
                if (observed.phase==api::Phase::retired) return why=="internal_error" ? 5 : 6;
                continue;
            }
            frame=event("result",id,*next,observed,mode);
            if (mode.turns) frame.append(request->flags.chat ? R"(,"input_kind":"chat")"
                                                            : R"(,"input_kind":"plain")");
            const bool hit=reply->answer_state==api::Disposition::hit;
            frame.append(hit ? R"(,"generation":false)" : R"(,"generation":true)");
            if (mode.answers) {
                frame.append(R"(,"answer_state":)");
                json::quoted(frame,disposition(reply->answer_state));
                json::number(frame,"generator_calls",hit ? 0 : 1);
            }
            json::generation(frame,*reply);
            if (mode.prefix) {
                if (hit) frame.append(R"(,"path":"answer_cache")");
                else if (reply->checkpoints.restored) frame.append(R"(,"path":"checkpoint")");
                else frame.append(reply->reused_tokens ? R"(,"path":"kv_prefix")" : R"(,"path":"cold")");
                json::number(frame,"reused_tokens",reply->reused_tokens);
                json::number(frame,"prompt_tokens_evaluated",hit ? 0 : reply->input_tokens-reply->reused_tokens);
                json::number(frame,"forwarded_tokens",reply->forwarded_tokens);
            }
            if (mode.journal) {
                json::number(frame,"captured",reply->checkpoints.captured);
                json::number(frame,"skipped",reply->checkpoints.skipped);
            }
        } else {
            frame=event(*action==Action::status ? "status" : "reset",id,*next,model.snapshot(),mode);
        }
        frame.push_back('}');
        wire::publish(out,frame);
        tick=*next;
    }
}
struct Session final {
    Profile profile;
    live::Channel* channel;
    std::optional<Count> bytes{};
    JournalOptions journal{};
    bool delta=false;
    CacheOptions answers{};
    bool turns=false;
};
int start(Buffer& in,Buffer& out,View path,Session session) {
    const auto [profile,channel,bytes,journal,delta,answers,turns]=session;
    if (profile!=Profile::direct && profile!=Profile::staged) return failed(out,"internal_error");
    namespace wt=api::cpu::wt;
    auto file=wt::Store::open(path,wt::Options{wt::default_bytes,1});
    if (!file) return failed(out,wt::reason(file.error()));
    const auto policy=profile==Profile::direct ? api::PrefixMode::linear : api::PrefixMode::blocked;
    if ((journal && !bytes) || (delta && (!journal || !channel))) return failed(out,"internal_error");
    if (answers && (!bytes || !channel)) return failed(out,"internal_error");
    // v7 exercises the two independent name lookups and token-buffer strategies.
    // Negotiation and execution use the same prepared owner; older modes stay unchanged.
    api::Options options;
    if (bytes) options.bytes=*bytes;
    if (turns && profile==Profile::staged) options.policy=api::tok::nx::TextBuffer::small;
    auto loaded=answers ? api::prepare_answers(std::move(*file),policy,*answers,options)
                 : delta ? api::prepare_delta(std::move(*file),policy,*journal,options)
                 : journal ? api::prepare_checkpoints(std::move(*file),policy,*journal,options)
                 : bytes ? api::prepare_prefix(std::move(*file),policy,options)
                         : api::prepare(std::move(*file),options);
    if (!loaded) return failed(out,api::reason(loaded.error()));
    std::optional<titan::chat::v1::Plan> chat;
    if (turns) chat=(*loaded)->chat_profile();
    if (profile==Profile::direct)
        return loop<wire::Direct,route::Scan>(in,out,**loaded,{"direct",channel,bytes.has_value(),journal,delta,answers,chat});
    return loop<wire::Staged,route::ByLength>(in,out,**loaded,{"staged",channel,bytes.has_value(),journal,delta,answers,chat});
}
} // namespace

int serve(Buffer& in,Buffer& out,View path,Profile profile) {
    return start(in,out,path,{profile,nullptr});
}
int serve_live(Buffer& in,Buffer& out,View path,Profile profile,std::optional<View> marker) {
    auto channel=live::Channel::open(marker);
    if (!channel) return failed(out,live::g::message(channel.error()));
    return start(in,out,path,{profile,channel->get()});
}
int serve_prefix(Buffer& in,Buffer& out,View path,PrefixOptions options) {
    auto channel=live::Channel::open(options.marker);
    if (!channel) return failed(out,live::g::message(channel.error()));
    return start(in,out,path,{options.profile,channel->get(),options.bytes});
}
int serve_checkpoints(Buffer& in,Buffer& out,View path,PrefixOptions options,api::cpu::Checkpoints journal) {
    auto channel=live::Channel::open(options.marker);
    if (!channel) return failed(out,live::g::message(channel.error()));
    return start(in,out,path,{options.profile,channel->get(),options.bytes,journal});
}
int serve_delta(Buffer& in,Buffer& out,View path,PrefixOptions options,api::cpu::Checkpoints journal) {
    auto channel=live::Channel::open(options.marker);
    if (!channel) return failed(out,live::g::message(channel.error()));
    return start(in,out,path,{options.profile,channel->get(),options.bytes,journal,true});
}
int serve_answers(Buffer& in,Buffer& out,View path,PrefixOptions options,api::AnswerOptions config) {
    auto channel=live::Channel::open(options.marker);
    if (!channel) return failed(out,live::g::message(channel.error()));
    return start(in,out,path,{options.profile,channel->get(),options.bytes,config.journal,config.delta,config});
}
int serve_chat(Buffer& in,Buffer& out,View path,ChatOptions options) {
    if ((!options.retain && (options.answer_bytes || options.journal)) ||
        (options.delta && !options.journal) || (options.ttl_ms && !options.answer_bytes))
        return failed(out,"invalid_arguments");
    auto channel=live::Channel::open(options.model.marker);
    if (!channel) return failed(out,live::g::message(channel.error()));
    auto bytes=options.retain ? std::optional{options.model.bytes} : std::nullopt;
    CacheOptions answers;
    if (options.answer_bytes)
        answers=api::AnswerOptions{*options.answer_bytes,options.ttl_ms,options.journal,options.delta};
    return start(in,out,path,{options.model.profile,channel->get(),bytes,options.journal,options.delta,answers,true});
}
} // namespace titan::service::v1

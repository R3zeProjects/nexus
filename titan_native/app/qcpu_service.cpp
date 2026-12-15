#include "titan/qcpu_service.hpp"
#include "titan/qcpu.hpp"
#include "nexus_next/wire.hpp"
#include "plain_json.hpp"
#include "titan/qwen2.hpp"
#include "titan/tokenizer.hpp"

#include <bit>
#include <charconv>
#include <new>
#include <limits>
#include <optional>
#include <sched.h>

namespace titan::qcpu::v1 {
namespace {
namespace wire=nexus::next::v1::wire;
enum class Input : std::uint8_t { ids,text,chat };
struct Request final {
    std::vector<Word> ids;
    Options options{};
    Count window=wt::default_bytes;
    bool logits=false;
    Input input=Input::ids;
    bool strict=false;
    Stop stop=Stop::length;
    std::optional<Count> system_bytes;
    [[nodiscard]] bool readable() const noexcept { return input!=Input::ids; }
};
template<class Number>
bool decimal(View text,Number& n) noexcept {
    if (text.empty() || (text.front()=='0' && text.size()!=1)) return false;
    const auto end=text.data()+text.size();
    const auto [p,ec]=std::from_chars(text.data(),end,n);
    return p==end && ec==std::errc{};
}
bool append_ids(View text,std::vector<Word>& out) {
    if (!out.empty()) return false;
    for (;;) {
        const auto comma=text.find(',');
        Word id{};
        if (!decimal(text.substr(0,comma),id)) return false;
        // Retain one sentinel beyond the limit for a domain error; never allocate by argv length.
        if (out.size()<=schema::max_positions) out.push_back(id);
        if (comma==View::npos) return true;
        text.remove_prefix(comma+1);
    }
}
std::optional<Request> parse(int argc,char** argv,Input input=Input::ids) {
    const bool text=input!=Input::ids,chat=input==Input::chat;
    if (argc<(text ? 5 : 7) || argc>(chat ? 19 : text ? 15 : 14) || View(argv[2]).empty()) return std::nullopt;
    Request r;
    r.input=input;
    if (chat) r.stop=Stop::eos;
    std::optional<Count> work,window,weight;
    bool steps=false,stop=false,output=false,workers=false;
    for (int i=3;i<argc;++i) {
        const View key(argv[i]);
        if (!text && key=="--logits" && !r.logits) {
            r.logits=true;
            continue;
        }
        if (++i==argc) return std::nullopt;
        const View value(argv[i]);
        if (text && key=="--stop" && !stop) {
            if (value!="length" && value!="eos") return std::nullopt;
            r.stop=value=="eos" ? Stop::eos : Stop::length;
            stop=true;
        } else if (text && key=="--output" && !output) {
            if (value!="bytes" && value!="text") return std::nullopt;
            r.strict=value=="text";
            output=true;
        } else if (chat && key=="--projection-workers" && !workers) {
            if (!decimal(value,r.options.projection_workers) ||
                (r.options.projection_workers!=1 && r.options.projection_workers!=2)) return std::nullopt;
            workers=true;
        } else if (chat && key=="--system-bytes" && !r.system_bytes) {
            Count n{};
            if (!decimal(value,n) || n>titan::qwen2::v1::max_input) return std::nullopt;
            r.system_bytes=n;
        } else if (!text && key=="--ids") {
            if (!append_ids(value,r.ids)) return std::nullopt;
        } else if (key=="--steps") {
            if (steps || !decimal(value,r.options.steps)) return std::nullopt;
            steps=true;
        } else {
            std::optional<Count>* field=nullptr;
            if (key=="--window-bytes") field=&window;
            if (key=="--weight-bytes") field=&weight;
            if (key=="--work-bytes") field=&work;
            Count n{};
            if (!field || field->has_value() || !decimal(value,n) || !n) return std::nullopt;
            *field=n;
        }
    }
    if ((!text && r.ids.empty()) || !steps) return std::nullopt;
    if (window) r.window=*window;
    if (weight) r.options.weight_bytes=*weight;
    if (work) r.options.work_bytes=*work;
    return r;
}
int reject(std::streambuf& out,View why) {
    std::string frame{R"({"event":"error","reason":")"};
    frame.append(why).append("\"}");
    wire::publish(out,frame);
    return why=="internal_error" ? 5 : 6;
}
void number(std::string& out,View key,Count value) {
    out.append(",\"").append(key).append("\":").append(std::to_string(value));
}
bool append_logits(std::string& frame,const num::Vector& logits) {
    frame.append(",\"logits\":[");
    bool comma=false;
    for (float value:logits) {
        char text[32];
        const auto [end,ec]=std::to_chars(text,text+sizeof text,value,std::chars_format::general,
                                          std::numeric_limits<float>::max_digits10);
        if (ec!=std::errc{}) return false;
        if (comma) frame.push_back(',');
        frame.append(text,end);
        comma=true;
    }
    frame.push_back(']');
    return true;
}
std::optional<std::string> result(const Request& req,const Reply& r,wt::Stats stats,
                                  bool stopped=false,View bytes={}) {
    std::string frame{R"({"event":"result","protocol":"titan-qwen2-)"};
    frame.append(req.input==Input::chat ? "chat/1" : req.readable() ? "text/1" : "ids/1")
         .append(R"(","profile":"qwen2-dense-cpu/1","backend":"cpu","generation":true,"finish_reason":")")
         .append(stopped ? "eos" : "length").push_back('"');
    number(frame,"prefill",r.stats.prefill);
    number(frame,"decode",r.stats.decode);
    number(frame,"kv_rows",r.stats.kv_rows);
    number(frame,"history",r.stats.history);
    number(frame,"outputs",r.stats.outputs);
    number(frame,"kv_bytes",r.budget.kv_bytes);
    number(frame,"scratch_bytes",r.budget.scratch_bytes);
    number(frame,"work_bytes",r.budget.work_bytes);
    number(frame,"window_bytes",req.window);
    number(frame,"peak_payload_bytes",stats.peak);
    number(frame,"live_payload_bytes",stats.live);
    frame.append(",\"ids\":[");
    bool comma=false;
    for (Word id:r.ids) {
        if (comma) frame.push_back(',');
        frame.append(std::to_string(id));
        comma=true;
    }
    frame.push_back(']');
    if (req.logits && !append_logits(frame,r.logits)) return std::nullopt;
    if (req.readable() && req.strict) {
        frame.append(",\"text\":");
        titan::plain_json::quoted(frame,bytes);
    } else if (req.readable()) {
        constexpr View hex="0123456789abcdef";
        frame.append(",\"bytes_hex\":\"");
        for (char c:bytes) {
            const auto b=static_cast<unsigned char>(c);
            frame.push_back(hex[b>>4]);
            frame.push_back(hex[b&15]);
        }
        frame.push_back('"');
    }
    frame.push_back('}');
    return frame;
}
} // namespace
int once(std::streambuf& out,int argc,char** argv) {
    const auto request=parse(argc,argv);
    if (!request) {
        wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    auto store=wt::Store::open(argv[2],{request->window,1});
    if (!store) return reject(out,wt::reason(store.error()));
    const auto reply=run(*store,request->ids,request->options);
    if (!reply) return reject(out,reason(reply.error()));
    const auto stats=store->stats();
    if (stats.live || stats.slots || !stats.peak || stats.peak>request->window)
        return reject(out,"internal_error");
    const auto frame=result(*request,*reply,stats);
    if (!frame) return reject(out,"internal_error");
    if (auto valid=store->verify();!valid) return reject(out,wt::reason(valid.error()));
    store->reset();
    wire::publish(out,*frame);
    return 0;
}
namespace {
bool dual_cpu_affinity() noexcept {
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    return ::sched_getaffinity(0,sizeof(cpus),&cpus)==0 && CPU_COUNT(&cpus)>=2;
}
int once_readable(std::FILE* in,std::streambuf& out,int argc,char** argv,Input input) {
    if (!in) throw wire::Closed::input;
    const auto request=parse(argc,argv,input);
    if (!request) {
        wire::publish(out,R"({"event":"fatal","reason":"invalid_arguments"})");
        return 2;
    }
    std::string frame;
    try {
        std::string prompt;
        for (;;) {
            const int c=std::fgetc(in);
            if (c==EOF) {
                if (std::ferror(in)) throw wire::Closed::input;
                break;
            }
            if (prompt.size()==titan::qwen2::v1::max_input) return reject(out,"input_limit");
            prompt.push_back(std::bit_cast<char>(static_cast<unsigned char>(c)));
        }
        // Receive the bounded request before reporting affinity failure, so an
        // installed client can verify the live image before sending the prompt.
        // No model is opened until this check succeeds.
        if (request->options.projection_workers==2 && !dual_cpu_affinity())
            return reject(out,"projection_affinity");
        const View raw(prompt);
        const auto n=static_cast<std::size_t>(request->system_bytes.value_or(0));
        if (n>raw.size()) return reject(out,"invalid_system");
        const auto system=request->system_bytes ? std::optional<View>{raw.substr(0,n)} : std::nullopt;
        const auto user=raw.substr(n);
        const bool chat=input==Input::chat;
        if (user.empty() || (chat && user.find('\0')!=View::npos)) return reject(out,"invalid_prompt");
        if (system && system->find('\0')!=View::npos) return reject(out,"invalid_system");
        if (!titan::tokenizer::v1::utf8_valid(user) || (system && !titan::tokenizer::v1::utf8_valid(*system)))
            return reject(out,"invalid_utf8");
        auto store=wt::Store::open(argv[2],{request->window,request->options.projection_workers});
        if (!store) return reject(out,wt::reason(store.error()));
        const auto reply=chat ? run_chat(*store,user,system,request->options,request->stop) :
                                run_text(*store,user,request->options,request->stop);
        if (!reply) return reject(out,reply.error());
        const auto stats=store->stats();
        if (stats.live || stats.slots || !stats.peak || stats.peak>request->window)
            return reject(out,"internal_error");
        if (request->strict && !titan::tokenizer::v1::utf8_valid(reply->bytes))
            return reject(out,"invalid_output_utf8");
        auto encoded=result(*request,reply->raw,stats,reply->stopped,reply->bytes);
        if (!encoded) return reject(out,"internal_error");
        if (auto valid=store->verify();!valid) return reject(out,wt::reason(valid.error()));
        frame=std::move(*encoded);
    } catch (const std::bad_alloc&) {
        return reject(out,"allocation_failed");
    }
    wire::publish(out,frame);
    return 0;
}
} // namespace
int once_text(std::FILE* in,std::streambuf& out,int argc,char** argv) {
    return once_readable(in,out,argc,argv,Input::text);
}
int once_chat(std::FILE* in,std::streambuf& out,int argc,char** argv) {
    return once_readable(in,out,argc,argv,Input::chat);
}
} // namespace titan::qcpu::v1

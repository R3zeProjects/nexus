#include "titan/qcpu_service.hpp"
#include "titan/qcpu.hpp"
#include "nexus_next/wire.hpp"

#include <charconv>
#include <limits>
#include <optional>

namespace titan::qcpu::v1 {
namespace {
namespace wire=nexus::next::v1::wire;
struct Request final {
    std::vector<Word> ids;
    Options options{};
    Count window=wt::default_bytes;
    bool logits=false;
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
std::optional<Request> parse(int argc,char** argv) {
    if (argc<7 || argc>14 || View(argv[2]).empty()) return std::nullopt;
    Request r;
    std::optional<Count> work,window,weight;
    bool steps=false;
    for (int i=3;i<argc;++i) {
        const View key(argv[i]);
        if (key=="--logits" && !r.logits) {
            r.logits=true;
            continue;
        }
        if (++i==argc) return std::nullopt;
        const View value(argv[i]);
        if (key=="--ids") {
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
    if (r.ids.empty() || !steps) return std::nullopt;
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
std::optional<std::string> result(const Request& req,const Reply& r,wt::Stats stats) {
    std::string frame{R"({"event":"result","protocol":"titan-qwen2-ids/1","profile":"qwen2-dense-cpu/1","backend":"cpu","generation":true,"finish_reason":"length")"};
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
} // namespace titan::qcpu::v1

#include "titan/prepared.hpp"
#include "../../src/prefix.hpp"
#include "../assertions.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <fstream>
#include <iterator>
#include <semaphore>
#include <thread>
#include <vector>

namespace {
namespace api=titan::completion::v1;
namespace cpu=api::cpu;
namespace cat=titan::catalog::v1;
namespace kv=cpu::detail;
using Ids=std::vector<cpu::Token>;
using Count=cpu::Count;
using E=cat::Error;
using namespace std::chrono_literals;
std::string base;
std::string path(std::string_view name) { return base+"/"+std::string(name)+".gguf"; }
struct Reader final : cat::SourceV1 {
    std::vector<char> storage;
    cat::Memory input;
    bool changed{};
    static std::vector<char> load() {
        std::ifstream f(path("text"),std::ios::binary);
        return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
    }
    Reader() : storage(load()),input(std::as_bytes(std::span(storage))) {}
    E verify() const noexcept override { return changed ? E::model_source_changed : E::ok; }
    cat::Count extent() const noexcept override { return input.extent(); }
    E read(cat::Count pos,std::span<std::byte> data) noexcept override { return input.read(pos,data); }
};
auto store(std::string_view name) {
    auto result=cpu::wt::Store::open(path(name),{257,1});
    CHECK(result);
    return std::move(*result);
}
api::Owner owner(std::string_view name,api::PrefixMode mode=api::PrefixMode::linear,api::Options options={}) {
    auto prepared=api::prepare_prefix(store(name),mode,options);
    CHECK(prepared);
    return std::move(*prepared);
}
template<class T>
void failed(const T& result,std::string_view why) {
    CHECK(!result);
    CHECK(api::reason(result.error())==why);
}
void compare(const cpu::Reply& a,const cpu::Reply& b) {
    CHECK(a.ids==b.ids && a.stopped==b.stopped);
    CHECK(a.workspace_bound_bytes==b.workspace_bound_bytes && a.kv_bytes==b.kv_bytes);
    CHECK(a.logits.size()==b.logits.size() && a.logits.size()==5);
    for (Count i=0;i<a.logits.size();++i)
        CHECK(std::bit_cast<unsigned>(a.logits[i])==std::bit_cast<unsigned>(b.logits[i]));
}
void sequences() {
    auto weights=store("gqa");
    const std::vector<Ids> inputs{{1,4},{1,4},{1,4,0,3,0},{1,4,0,0},{1,4},{1},{3,4},{3,4,0}};
    for (auto reduce:{cpu::num::ordered,cpu::num::fused}) {
        for (auto match:{kv::linear,kv::blocked}) {
            kv::Prefix rows({match});
            cpu::Options opts;
            opts.reduce=reduce;
            Ids previous;
            for (const auto& ids:inputs) {
                const auto warm=kv::resume({weights,rows},ids,3,opts,{});
                const auto cold=cpu::run(weights,ids,3,opts);
                CHECK(warm && cold);
                compare(*warm,*cold);
                Count reused=0;
                while (reused<ids.size()-1 && reused<previous.size() && ids[reused]==previous[reused]) ++reused;
                CHECK(warm->reused_tokens==reused && cold->reused_tokens==0);
                CHECK(warm->forwarded_tokens+reused==cold->forwarded_tokens);
                CHECK(!rows.retained().tokens);
                rows.publish();
                previous=ids;
                previous.insert(previous.end(),warm->ids.begin(),warm->ids.end()-1);
                CHECK(rows.retained().tokens==previous.size() && rows.retained().bytes==16*previous.size());
            }
        }
    }
}
thread_local Count reductions{};
double counted(double sum,float a,float b) noexcept {
    ++reductions;
    return cpu::num::ordered(sum,a,b);
}
void proof() {
    auto weights=store("gqa");
    const Ids ids{1,4,0,3};
    cpu::Options opts;
    opts.reduce=counted;
    kv::Prefix rows;
    for (Count reuse:{0U,3U,3U}) {
        reductions=0;
        auto result=kv::resume({weights,rows},ids,3,opts,{});
        CHECK(result && result->reused_tokens==reuse && result->forwarded_tokens==6-reuse);
        // Q/K/V/O matrices: 16+8+8+16; SwiGLU: 32*3; output: 4*5 only at predictions.
        CHECK(reductions==(6-reuse)*144+3*20);
        rows.publish();
    }
    for (auto mode:{api::PrefixMode::linear,api::PrefixMode::blocked}) {
        for (bool late:{false,true}) {
            auto model=owner(late ? "late" : "eos",mode);
            for (unsigned i=0;i<2;++i) {
                auto reply=model->answer("X",4);
                CHECK(reply && reply->stopped && reply->ids.size()==Count(late));
                CHECK(reply->output==(late ? "A" : ""));
                CHECK(reply->reused_tokens==(i==0 ? 0 : reply->input_tokens-1));
                const auto n=reply->input_tokens+reply->ids.size();
                CHECK(reply->forwarded_tokens+reply->reused_tokens==n);
                const auto observed=model->snapshot().prefix;
                CHECK(observed.tokens==n && observed.bytes==16*n && observed.bytes<reply->kv_bytes);
            }
        }
    }
}
struct Refuse final : api::ByteSinkV1 {
    bool append(std::string_view) noexcept override { return false; }
};
void errors() {
    auto model=owner("text");
    const auto ready=model->snapshot().prefix;
    CHECK(!ready.tokens && !ready.bytes && ready.index==sizeof(kv::Prefix));
    CHECK(ready.budget==cpu::Options{}.bytes);
    auto reference=model->answer("X",3);
    CHECK(reference && !reference->reused_tokens);
    api::Options o;
    o.bytes=reference->kv_bytes+reference->workspace_bound_bytes+ready.index;
    auto tight=owner("text",api::PrefixMode::blocked,o);
    for (unsigned i=0;i<2;++i) {
        CHECK(tight->answer("X",3));
        failed(tight->answer("X",4),"budget_exhausted");
        CHECK(tight->snapshot().prefix.tokens==0);
    }
    --o.bytes;
    auto short_by_one=owner("text",api::PrefixMode::linear,o);
    failed(short_by_one->answer("X",3),"budget_exhausted");
    o.bytes=ready.index;
    failed(api::prepare_prefix(store("text"),api::PrefixMode::linear,o),"budget_exhausted");
    failed(api::prepare_prefix(store("text"),static_cast<api::PrefixMode>(87)),"invalid_limits");
    std::stop_source cancel;
    cancel.request_stop();
    failed(model->answer("X",2,cancel.get_token()),"cancelled");
    CHECK(model->snapshot().prefix.tokens==0);
    auto retry=model->answer("X",3);
    CHECK(retry && !retry->reused_tokens && retry->output==reference->output);
    Refuse refuse;
    failed(model->stream("X",3,refuse),"sink_rejected");
    CHECK(!model->snapshot().prefix.tokens);
    CHECK(model->answer("X",2));
    failed(model->answer("X",6),"context_exceeded");
    CHECK(!model->snapshot().prefix.tokens);
    CHECK(model->answer("X",2));
    failed(model->answer("\xff",2),"invalid_utf8");
    CHECK(!model->snapshot().prefix.tokens);
    auto split=owner("split");
    CHECK(split->answer("X",2));
    failed(split->answer("X",1),"invalid_output_utf8");
    CHECK(!split->snapshot().prefix.tokens);
    CHECK(split->answer("X",2));
    auto weights=store("gqa");
    kv::Prefix rows;
    CHECK(kv::resume({weights,rows},Ids{1,4},2,{},{}));
    rows.publish();
    auto bad=kv::resume({weights,rows},Ids{1,5},2,{},{});
    CHECK(!bad && bad.error().code==cpu::Error::invalid_id && !rows.size() && !rows.retained().tokens);
}
struct Pause final : api::ByteSinkV1 {
    std::binary_semaphore entered{0},release{0};
    bool append(std::string_view) noexcept override {
        entered.release();
        return release.try_acquire_for(12s);
    }
};
void ownership() {
    auto src=std::make_shared<Reader>();
    auto shared=cpu::wt::Store::attach(src,{257,1});
    CHECK(shared);
    auto one=api::prepare_prefix(std::move(*shared),api::PrefixMode::blocked);
    CHECK(one);
    auto a=std::move(*one);
    auto b=owner("text");
    CHECK(a->answer("X",3));
    CHECK(!b->snapshot().prefix.tokens);
    const auto independent=b->answer("X",3);
    CHECK(independent && !independent->reused_tokens);
    Pause sink;
    std::stop_source stop;
    api::Result response;
    std::jthread caller([&]{response=a->stream("X",3,sink,stop.get_token());});
    CHECK(sink.entered.try_acquire_for(12s));
    CHECK(a->snapshot().phase==api::Phase::running && !a->snapshot().prefix.tokens);
    failed(a->answer("X",3),"busy");
    failed(a->forget(),"busy");
    CHECK(stop.request_stop());
    sink.release.release();
    caller.join();
    failed(response,"cancelled");
    CHECK(a->snapshot().phase==api::Phase::idle && !a->snapshot().prefix.tokens);
    auto next=a->answer("X",3);
    CHECK(next && !next->reused_tokens && next->output==independent->output);
    CHECK(a->forget() && !a->snapshot().prefix.tokens && b->snapshot().prefix.tokens>0);
    CHECK(a->answer("X",3));
    src->changed=true;
    failed(a->answer("X",3),"model_source_changed");
    CHECK(a->snapshot().phase==api::Phase::retired && !a->snapshot().prefix.tokens);
    src->changed=false;
    failed(a->answer("X",3),"model_retired");
    CHECK(b->answer("X",3));
}
void group(int n) {
    switch(n) {
    case 1: sequences();break;
    case 2: proof();break;
    case 3: errors();break;
    case 4: ownership();break;
    default: CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) {
    if (argc<2) return 2;
    base=argv[1];
    return test::run(argc-1,argv+1,4,group);
}

#include "titan/prepared.hpp"
#include "../../src/checkpoints.hpp"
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
constexpr Count cap=Count{1}<<20;
constexpr Count index=sizeof(kv::Journal);
constexpr cpu::Checkpoints policy{cap,3,1,false};
api::Owner owner(std::string_view name,cpu::Checkpoints config=policy) {
    auto prepared=api::prepare_checkpoints(store(name),api::PrefixMode::blocked,config);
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
thread_local Count reductions{};
double counted(double sum,float a,float b) noexcept {
    ++reductions;
    return cpu::num::ordered(sum,a,b);
}
void restore() {
    auto weights=store("gqa");
    const Ids root{1,4,0,3},branch{1,4,0,2},shorter{1,4},miss{2,4};
    for (auto reduce:{counted,cpu::num::fused}) {
        for (auto match:{kv::linear,kv::blocked}) {
            kv::Prefix rows({match});
            kv::Journal j({cap,4,1,false});
            cpu::Options opts;
            opts.reduce=reduce;
            const auto ask=[&](const Ids& ids,bool force,Count n,bool restored,Count retained) {
                const auto cold=cpu::run(weights,ids,3,opts);
                reductions=0;
                const auto hit=kv::resume({weights,rows,&j,force},ids,3,opts,{});
                CHECK(cold && hit);
                CHECK(hit->checkpoints.restored==restored && hit->reused_tokens==n);
                CHECK(hit->forwarded_tokens+n==cold->forwarded_tokens);
                CHECK(hit->checkpoints.captured==ids.size()-1-n && !hit->checkpoints.skipped);
                if (reduce==counted) CHECK(reductions==(ids.size()+2-n)*144+3*20);
                compare(*cold,*hit);
                j.publish();rows.publish();
                CHECK(j.retained().count==retained);
            };
            ask(root,false,0,false,3);
            ask(root,true,3,true,3);
            ask(branch,true,3,true,3);
            ask(shorter,true,1,true,1);
            // The independent decoder fixture gives [0,3,0] after [1,4].
            ask(root,false,3,false,1); // use live rows, do not backfill skipped snapshots
            ask(miss,true,0,false,1);
            rows.discard(); // simulate loss of the live tail without owner reset
            ask(miss,false,1,true,1);
        }
    }
}
void cadence() {
    auto weights=store("gqa");
    const Ids ids{1,4,0,3};
    for (bool decode:{false,true}) for (Count stride:{1u,2u,3u,4u,5u,6u,7u}) {
        const Count last=decode ? 6 : 3;
        for (Count bytes:{index,cap}) {
            kv::Prefix rows;
            kv::Journal j({bytes,8,stride,decode});
            auto reply=kv::resume({weights,rows,&j},ids,3,{},{});
            CHECK(reply && !reply->checkpoints.restored);
            CHECK(reply->checkpoints.captured==(bytes==index ? 0 : last/stride));
            CHECK(reply->checkpoints.skipped==(bytes==index ? last/stride : 0));
            j.publish();
            CHECK(j.retained().latest==reply->checkpoints.captured*stride);
            CHECK(j.retained().count==reply->checkpoints.captured);
            CHECK(j.retained().bytes==20*stride*j.retained().count*(j.retained().count+1)/2);
        }
    }
    for (auto name:{"late","eos"}) {
        auto a=owner(name,{cap,8,1,true});
        auto result=a->answer("X",4);
        CHECK(result && result->stopped);
        CHECK(result->checkpoints.captured==result->input_tokens+result->ids.size());
        CHECK(a->snapshot().checkpoints.latest==result->checkpoints.captured);
        auto live=a->answer("X",3);
        CHECK(live && !live->checkpoints.restored);
        auto replay=a->continue_from("X",3,{nullptr,true,true});
        CHECK(replay && replay->checkpoints.restored && replay->ids==result->ids);
    }
}
struct Refuse final : api::ByteSinkV1 {
    bool append(std::string_view) noexcept override { return false; }
};
bool empty(const api::Prepared& a) {
    const auto s=a.snapshot();
    return !s.prefix.tokens && !s.prefix.bytes && s.checkpoints==cpu::CheckpointState{};
}
void errors() {
    const api::Continuation force{nullptr,true,true},no{nullptr,false,true};
    auto a=owner("text");
    CHECK(empty(*a) && a->snapshot().checkpoint_index==index);
    auto cold=a->continue_from("X",3,force);
    CHECK(cold && !cold->reused_tokens && cold->checkpoints.captured==cold->input_tokens-1);
    const auto retry=[&]{
        CHECK(empty(*a));
        auto next=a->continue_from("X",3,force);
        CHECK(next && !next->reused_tokens && next->output==cold->output);
        CHECK(a->snapshot().checkpoints.count>0);
    };
    auto disabled=a->continue_from("X",3,no);
    CHECK(disabled && !disabled->reused_tokens && !disabled->checkpoints.captured);
    retry();
    Refuse sink;
    failed(a->continue_from("X",3,{&sink,true,true}),"sink_rejected");retry();
    failed(a->continue_from("\xff",3,force),"invalid_utf8");retry();
    failed(a->answer("X",6),"context_exceeded");retry();
    CHECK(a->forget());retry();
    auto split=owner("split");
    CHECK(split->answer("X",2));
    failed(split->continue_from("X",1,force),"invalid_output_utf8");CHECK(empty(*split));
    auto ordinary=api::prepare_prefix(store("text"),api::PrefixMode::linear);
    CHECK(ordinary);
    failed((*ordinary)->continue_from("X",1,force),"invalid_request");
    failed(api::prepare_checkpoints(store("text"),api::PrefixMode::blocked,{0}),"invalid_limits");
    failed(api::prepare_checkpoints(store("text"),api::PrefixMode::blocked,{index-1}),"budget_exhausted");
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
    auto one=api::prepare_checkpoints(std::move(*shared),api::PrefixMode::blocked,policy);
    CHECK(one);
    auto a=std::move(*one);
    auto b=owner("text");
    CHECK(a->answer("X",3));
    CHECK(empty(*b) && a->snapshot().checkpoints.count);
    const auto independent=b->answer("X",3);
    CHECK(independent && !independent->reused_tokens);
    Pause sink;
    std::stop_source stop;
    api::Result response;
    std::jthread caller([&]{response=a->continue_from("X",3,{&sink,true,true},stop.get_token());});
    CHECK(sink.entered.try_acquire_for(12s));
    CHECK(a->snapshot().phase==api::Phase::running && !a->snapshot().prefix.tokens);
    failed(a->answer("X",3),"busy");
    failed(a->forget(),"busy");
    for (int i=0;i<100;++i) CHECK(a->snapshot().checkpoints.count<=3);
    CHECK(stop.request_stop());
    sink.release.release();
    caller.join();
    failed(response,"cancelled");
    CHECK(a->snapshot().phase==api::Phase::idle && empty(*a));
    auto next=a->answer("X",3);
    CHECK(next && !next->reused_tokens && next->output==independent->output);
    CHECK(a->forget() && !a->snapshot().prefix.tokens && b->snapshot().prefix.tokens>0);
    CHECK(a->answer("X",3));
    src->changed=true;
    failed(a->continue_from("X",3,{nullptr,true,true}),"model_source_changed");
    CHECK(a->snapshot().phase==api::Phase::retired && empty(*a));
    src->changed=false;
    failed(a->answer("X",3),"model_retired");
    CHECK(b->answer("X",3));
}
void group(int n) {
    switch(n) {
    case 1: restore();break;
    case 2: cadence();break;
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

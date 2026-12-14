#include "observed.hpp"
#include "../../src/answers.hpp"
#include "../assertions.hpp"

#include <chrono>
#include <cfenv>
#include <semaphore>
#include <thread>

namespace {
using namespace observed;
using Mark=api::Disposition;
using namespace std::chrono_literals;
std::string base;
std::string path(std::string_view name) { return base+"/"+std::string(name)+".gguf"; }
auto store(std::string_view name) {
    auto result=cpu::wt::Store::open(path(name),{257,1});
    CHECK(result);
    return std::move(*result);
}
constexpr Count cap=Count{1}<<20,index=sizeof(api::detail::Answers);
constexpr cpu::Checkpoints journal{cap,3,1,false};
constexpr api::AnswerOptions policy{cap,0,journal,true};
api::Owner owner(std::string_view name,api::AnswerOptions config=policy) {
    auto prepared=api::prepare_answers(store(name),api::PrefixMode::blocked,config);
    CHECK(prepared);
    return std::move(*prepared);
}
template<class T>
void failed(const T& result,std::string_view why) {
    CHECK(!result);CHECK(api::reason(result.error())==why);
}
bool empty(const api::Prepared& a) {
    const auto s=a.snapshot();
    return !s.prefix.tokens && !s.prefix.bytes && s.checkpoints==cpu::CheckpointState{} &&
        s.answers==api::AnswerState{};
}
void routing() {
    for (const auto mode:{api::PrefixMode::linear,api::PrefixMode::blocked})
        for (const auto config:{api::AnswerOptions{cap},api::AnswerOptions{cap,0,journal},policy}) {
            auto src=std::make_shared<Source>(path("text"));
            auto file=cpu::wt::Store::attach(src,{257,1});CHECK(file);
            api::Options options;options.reduce=counted;
            auto result=api::prepare_answers(std::move(*file),mode,config,options);CHECK(result);
            auto& model=**result;
            CHECK(empty(model) && model.snapshot().answer_index==index);
            src->reset();
            Sink out;
            const auto cold=model.stream("X",3,out);
            CHECK(cold && cold->answer_state==Mark::stored && cold->ids.size()==3 && out.parts);
            CHECK(reductions && src->total_bytes && src->read_calls);
            const auto before=model.snapshot();
            CHECK(before.answers.count==1 && before.answers.bytes==(cold->input_tokens+3)*4+cold->output.size());
            if (config.delta) CHECK(model.audit_snapshots()->verified==before.checkpoints.count);
            src->reset();out.parts=0;
            const auto hit=model.continue_from("X",3,{&out,true,config.journal.has_value()});
            CHECK(hit && hit->answer_state==Mark::hit && hit->ids==cold->ids &&
                  hit->output==cold->output && hit->stopped==cold->stopped);
            CHECK(!hit->forwarded_tokens && !hit->reused_tokens && !out.parts && !reductions &&
                  !src->total_bytes && !src->read_calls && src->checks);
            const auto after=model.snapshot();
            CHECK(after.answers==before.answers && after.checkpoints==before.checkpoints &&
                  after.prefix.tokens==before.prefix.tokens && after.prefix.bytes==before.prefix.bytes);
            CHECK(model.answer("X",2)->answer_state==Mark::stored && reductions);
            CHECK(model.snapshot().answers.count==2);
            CHECK(model.continue_from("X",3,{nullptr,true,false,"",false})->answer_state==Mark::bypassed);
            CHECK(model.continue_from("X",3,{nullptr,false})->answer_state==Mark::bypassed);
            CHECK(!model.snapshot().prefix.bytes && !model.snapshot().checkpoints.count);
            CHECK(model.answer("X",3)->answer_state==Mark::hit && !model.snapshot().prefix.bytes);
            const auto change=[&](std::string_view ns,bool read=true) {
                return model.continue_from("X",3,{nullptr,true,false,ns,read});
            };
            auto swapped=change("A");
            CHECK(swapped && swapped->answer_state==Mark::stored && !swapped->reused_tokens);
            CHECK(change("A")->answer_state==Mark::hit);
            CHECK(change("B",false)->answer_state==Mark::bypassed && !model.snapshot().answers.count);
            CHECK(change("A")->answer_state==Mark::stored && model.snapshot().answers.count==1);
            CHECK(model.answer("X",3)->answer_state==Mark::stored);
            src->reset();src->changed=true;
            failed(model.answer("X",3),"model_source_changed");
            CHECK(empty(model) && !reductions && !src->read_calls && src->checks);
            src->changed=false;
            failed(model.answer("X",3),"model_retired");
        }
}
void refusals() {
    failed(api::prepare_answers(store("text"),api::PrefixMode::linear,{0}),"invalid_limits");
    failed(api::prepare_answers(store("text"),api::PrefixMode::linear,{index-1}),"budget_exhausted");
    failed(api::prepare_answers(store("text"),api::PrefixMode::linear,{cap,0,{},true}),"invalid_limits");
    auto exact=owner("text",{index});
    CHECK(exact->answer("X",3)->answer_state==Mark::no_space);
    CHECK(!exact->snapshot().answers.count);
    auto eos=owner("eos");
    CHECK(eos->answer("X",3)->answer_state==Mark::empty);
    CHECK(eos->answer("X",3)->answer_state==Mark::empty && !eos->snapshot().answers.count);
    auto late=owner("late");
    const auto stop_answer=late->answer("X",3);
    CHECK(stop_answer && stop_answer->stopped && stop_answer->ids.size()==1);
    const auto hit=late->answer("X",3);
    CHECK(hit && hit->stopped && hit->answer_state==Mark::hit && hit->ids==stop_answer->ids);
    auto a=owner("text");
    CHECK(a->answer("X",3));
    CHECK(std::fesetround(FE_DOWNWARD)==0);
    failed(a->answer("X",3),"floating_environment");
    CHECK(std::fesetround(FE_TONEAREST)==0);
    CHECK(empty(*a) && a->answer("X",3));
    failed(a->continue_from("X",3,{nullptr,true,false,std::string(257,'a')}),"invalid_request");
    CHECK(empty(*a));
    CHECK(a->answer("X",3));
    failed(a->answer("\xFF",3),"invalid_utf8");
    CHECK(empty(*a) && a->answer("X",3));
    Sink reject;reject.accept=false;
    failed(a->stream("X",4,reject),"sink_rejected");
    CHECK(empty(*a) && a->answer("X",3)->answer_state==Mark::stored);
    std::stop_source stop;
    CHECK(stop.request_stop());
    failed(a->answer("X",3,stop.get_token()),"cancelled");
    CHECK(empty(*a) && a->answer("X",3));
    failed(a->audit_snapshots(stop.get_token()),"cancelled");
    CHECK(empty(*a));
    auto older=api::prepare_delta(store("text"),api::PrefixMode::linear,journal);CHECK(older);
    failed((*older)->continue_from("X",3,{nullptr,true,false,"A"}),"invalid_request");
    CHECK((*older)->answer("X",3)->answer_state==Mark::bypassed);
    CHECK((*older)->answer("X",3)->answer_state==Mark::bypassed);
}
struct Pause final : api::ByteSinkV1 {
    std::binary_semaphore entered{0},release{0};
    bool append(std::string_view) noexcept override {
        entered.release();
        return release.try_acquire_for(12s);
    }
};
void ownership() {
    auto a=owner("text");
    auto b=owner("text");
    CHECK(a->answer("X",3)->answer_state==Mark::stored);
    CHECK(empty(*b));
    CHECK(b->answer("X",3)->answer_state==Mark::stored);
    Pause sink;
    std::stop_source stop;
    api::Result response;
    std::jthread caller([&]{response=a->stream("X",2,sink,stop.get_token());});
    CHECK(sink.entered.try_acquire_for(12s));
    CHECK(a->snapshot().phase==api::Phase::running);
    failed(a->answer("X",3),"busy");
    failed(a->forget(),"busy");
    failed(a->audit_snapshots(),"busy");
    CHECK(stop.request_stop());
    sink.release.release();
    caller.join();
    failed(response,"cancelled");
    CHECK(a->snapshot().phase==api::Phase::idle && empty(*a));
    CHECK(b->answer("X",3)->answer_state==Mark::hit);
    CHECK(a->answer("X",3)->answer_state==Mark::stored);
    CHECK(a->forget() && empty(*a));
    std::atomic<bool> done{};
    std::jthread inspect([&]{while (!done) {
        const auto v=a->snapshot().answers;
        if (v.count>128 || v.bytes>v.capacity || v.capacity>cap-index || (!v.count && v.bytes))
            std::abort();
    }});
    for (int i=0;i<120;++i) {
        CHECK(a->answer("X",1)->answer_state==Mark::stored);
        CHECK(a->answer("X",1)->answer_state==Mark::hit);
        CHECK(a->forget());
    }
    done=true;inspect.join();
}
void group(int n) {
    switch(n) {
    case 1:routing();break;
    case 2:refusals();break;
    case 3:ownership();break;
    default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) {
    if (argc<2) return 2;
    base=argv[1];
    return test::run(argc-1,argv+1,3,group);
}

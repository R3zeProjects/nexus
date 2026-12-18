#include "../answers/observed.hpp"
#include "../assertions.hpp"
#include "../../src/answers.hpp"

#include <chrono>
#include <semaphore>
#include <thread>

namespace {
using namespace observed;
using Mark=api::Disposition;
using namespace std::chrono_literals;
using namespace std::string_view_literals;
using api::Turn;
namespace chat=titan::chat::v1;
constexpr Count cap=Count{1}<<20,index=sizeof(api::detail::Answers);
constexpr cpu::Checkpoints journal{cap,4,16,false};
constexpr api::AnswerOptions policy{cap,0,journal,true};
std::string base;
std::string path(std::string_view name) { return base+"/"+std::string(name)+".gguf"; }
auto store(std::string_view name) {
    auto result=cpu::wt::Store::open(path(name),{257,1});
    CHECK(result);
    return std::move(*result);
}
api::Owner owner(std::string_view name) {
    auto prepared=api::prepare_answers(store(name),api::PrefixMode::blocked,policy);
    CHECK(prepared);
    return std::move(*prepared);
}
template<class T>
void failed(const T& result,std::string_view why) {
    CHECK(!result);
    CHECK(api::reason(result.error())==why);
}
bool empty(const api::Prepared& a) {
    const auto s=a.snapshot();
    return !s.prefix.tokens && !s.prefix.bytes && s.checkpoints==cpu::CheckpointState{} &&
        s.answers==api::AnswerState{};
}
constexpr Turn input{"X",true,"Guide"};
constexpr auto ready="<|im_start|>system\nGuide<|im_end|>\n<|im_start|>user\nX<|im_end|>\n<|im_start|>assistant\n";
void routing() {
    const auto direct=api::generate(store("yes"),ready,3);
    CHECK(direct && direct->ids.size()==3 && direct->output=="AAA");
    for (int mode=0;mode!=7;++mode) {
        const auto choice=mode%2 ? api::PrefixMode::blocked : api::PrefixMode::linear;
        auto src=std::make_shared<Source>(path("yes"));
        auto file=cpu::wt::Store::attach(src,{257,1});CHECK(file);
        api::Options options;
        options.reduce=counted;
        options.policy=mode%2 ? api::tok::nx::TextBuffer::small : api::tok::nx::TextBuffer::estimate;
        const auto open=[&]() -> api::Open {
            if (!mode) return api::prepare(std::move(*file),options);
            if (mode==1) return api::prepare_prefix(std::move(*file),choice,options);
            if (mode==2) return api::prepare_checkpoints(std::move(*file),choice,journal,options);
            if (mode==3) return api::prepare_delta(std::move(*file),choice,journal,options);
            const auto config=mode==4 ? api::AnswerOptions{cap} : api::AnswerOptions{cap,0,journal,mode==6};
            return api::prepare_answers(std::move(*file),choice,config,options);
        };
        auto result=open();
        CHECK(result);
        auto& model=**result;
        CHECK(model.chat_profile().name()=="chatml");
        CHECK(empty(model));
        src->reset();
        Sink out;
        const auto cold=model.turn(input,3,{&out});
        CHECK(cold && cold->ids==direct->ids && cold->output==direct->output && out.parts==3);
        CHECK(cold->input_tokens==direct->input_tokens && cold->forwarded_tokens &&
              !cold->reused_tokens && reductions && src->total_bytes);
        if (mode==3 || mode==6) {
            const auto verified=model.audit_snapshots();
            CHECK(verified && verified->verified>0 && verified->verified==model.snapshot().checkpoints.count);
        }
        src->reset();
        const auto second=model.turn(input,3);
        CHECK(second && second->ids==cold->ids && second->output==cold->output);
        if (mode>=4) {
            CHECK(second->answer_state==Mark::hit && !second->forwarded_tokens && !reductions &&
                  !src->total_bytes && !src->read_calls);
            CHECK(model.answer(ready,3)->answer_state==Mark::hit);
            CHECK(model.turn(input,2)->answer_state==Mark::stored);
            CHECK(model.turn(input,3,{nullptr,true,false,"other"})->answer_state==Mark::stored);
        } else {
            CHECK(second->answer_state==Mark::bypassed && second->forwarded_tokens && reductions);
            CHECK((second->reused_tokens>0)==(mode>0));
        }
        CHECK(model.forget() && empty(model));
        CHECK(model.turn(input,3)->input_tokens==cold->input_tokens);
        const auto changed=model.turn({"X",true,"Other"},3);
        CHECK(changed && changed->input_tokens==cold->input_tokens && changed->answer_state!=Mark::hit &&
              changed->forwarded_tokens);
        CHECK(model.turn({"X",true},3)->input_tokens<cold->input_tokens);
        CHECK(model.turn({"X",false},3)->input_tokens<cold->input_tokens);
        CHECK(model.turn({"A<s></s>",true,"<unk>"},3));
        CHECK(model.forget() && empty(model));
    }
}
void refusals() {
    for (const auto name:{"no"sv,"unknown"sv,"nul"sv,"blank"sv,"type"sv}) {
        auto a=owner(name);
        CHECK(a->chat_profile().name().empty());
        CHECK(a->chat_profile().status()==(name=="no" ? chat::Status::missing : chat::Status::unsupported));
        CHECK(a->answer("X",3));
        failed(a->turn(input,3),name=="no" ? "missing_chat_template" : "unsupported_chat_template");
        CHECK(empty(*a) && a->answer("X",3)->answer_state==Mark::stored);
    }
    failed(api::prepare(store("user")),"invalid_dictionary");
    failed(api::prepare(store("control")),"invalid_controls");
    failed(api::prepare(store("arch")),"unsupported_architecture");
    failed(api::prepare(store("dict")),"unsupported_tokenizer");
    auto legacy=owner("yandex");
    CHECK(legacy->turn({"X",true},3));
    failed(legacy->turn(input,3),"unsupported_system_role");
    CHECK(empty(*legacy));
    auto a=owner("yes");
    const auto bad=[&](Turn t,std::string_view why) {
        CHECK(a->turn(input,3));
        failed(a->turn(t,3),why);
        CHECK(empty(*a));
        CHECK(a->turn(input,3)->answer_state==Mark::stored);
    };
    bad({"",true},"invalid_prompt");
    bad({"X",true,"x\0"sv},"invalid_system");
    bad({"X",true,"\x80"},"invalid_utf8");
    bad({"X",true,std::string(65536,'s')},"input_limit");
    bad({"X",true,std::string(128,'s')},"context_exceeded");
    bad({"X",false,""},"system_requires_chat");
    bad({"X",true,std::nullopt,"high"},"reasoning_effort_requires_qwen4_chat");
    bad({"X",false,std::nullopt,""},"reasoning_effort_requires_qwen4_chat");
    Sink reject;reject.accept=false;
    failed(a->turn(input,2,{&reject}),"sink_rejected");
    CHECK(empty(*a) && a->turn(input,3)->answer_state==Mark::stored);
    std::stop_source stop;
    stop.request_stop();
    failed(a->turn(input,3,{},stop.get_token()),"cancelled");
    CHECK(empty(*a));
}
struct Pause final : api::ByteSinkV1 {
    std::binary_semaphore entered{0},release{0};
    bool append(std::string_view) noexcept override {
        entered.release();
        return release.try_acquire_for(12s);
    }
};
void ownership() {
    auto a=owner("yes");
    auto b=owner("yes");
    CHECK(a->turn(input,3)->answer_state==Mark::stored);
    CHECK(empty(*b));
    CHECK(b->turn(input,3)->answer_state==Mark::stored);
    Pause sink;
    std::stop_source stop;
    api::Result response;
    std::jthread caller([&]{response=a->turn(input,2,{&sink},stop.get_token());});
    CHECK(sink.entered.try_acquire_for(12s));
    CHECK(a->snapshot().phase==api::Phase::running);
    failed(a->turn(input,3),"busy");
    failed(a->forget(),"busy");
    failed(a->audit_snapshots(),"busy");
    CHECK(stop.request_stop());
    sink.release.release();
    caller.join();
    failed(response,"cancelled");
    CHECK(a->snapshot().phase==api::Phase::idle && empty(*a));
    CHECK(b->turn(input,3)->answer_state==Mark::hit);
    CHECK(a->turn(input,3)->answer_state==Mark::stored);
    CHECK(a->forget() && empty(*a));
    std::atomic<bool> done{};
    std::jthread inspect([&]{while (!done) {
        if (a->chat_profile().name()!="chatml") std::abort();
        const auto v=a->snapshot().answers;
        if (v.count>128 || v.bytes>v.capacity || v.capacity>cap-index || (!v.count && v.bytes))
            std::abort();
    }});
    for (int i=0;i<20;++i) {
        CHECK(a->turn(input,1)->answer_state==Mark::stored);
        CHECK(a->turn(input,1)->answer_state==Mark::hit);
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

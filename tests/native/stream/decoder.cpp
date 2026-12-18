#include "titan/prepared.hpp"
#include "../assertions.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iterator>
#include <semaphore>
#include <thread>

namespace {
namespace api=titan::completion::v1;
namespace cpu=api::cpu;
namespace cat=titan::catalog::v1;
using E=cat::Error;
using namespace std::chrono_literals;

std::vector<char> payload;
class Source final : public cat::SourceV1 {
    cat::Memory data_{std::as_bytes(std::span(payload))};
public:
    bool changed{};
    unsigned reads{};
    cat::Count extent() const noexcept override { return data_.extent(); }
    E verify() const noexcept override { return changed ? E::model_source_changed : E::ok; }
    E read(cat::Count offset,std::span<std::byte> target) noexcept override {
        ++reads;
        return data_.read(offset,target);
    }
};
cpu::wt::Store attach(const std::shared_ptr<Source>& source) {
    auto store=cpu::wt::Store::attach(source,{257,1});
    CHECK(store);
    return std::move(*store);
}
api::Owner prepare(const std::shared_ptr<Source>& src) {
    auto owner=api::prepare(attach(src));
    CHECK(owner);
    return std::move(*owner);
}
template<class T>
void failed(const T& result,std::string_view why) {
    CHECK(!result);
    CHECK(api::reason(result.error())==why);
}
void clean(const api::Prepared& model) {
    const auto sample=model.snapshot();
    CHECK(sample.phase==api::Phase::idle && !sample.payload.live && !sample.payload.slots);
}
struct Count final : cpu::TokenSinkV1 {
    Source& reader;
    unsigned calls{},previous{};
    std::stop_source* halt{};
    bool accept=true;
    explicit Count(Source& src) : reader(src) {}
    bool write(cpu::Token id) noexcept override {
        CHECK(id==260 && reader.reads>previous);
        previous=reader.reads;
        ++calls;
        if (halt) halt->request_stop();
        return accept;
    }
};
void tokens() {
    static_assert(cpu::TokenSinkV1::version==1 && api::ByteSinkV1::version==1);
    auto source=std::make_shared<Source>();
    auto store=attach(source);
    const std::array<cpu::Token,1> input{1};
    Count count(*source);
    cpu::Options options;
    options.sink=&count;
    auto regular=cpu::run(store,input,4);
    auto live=cpu::run(store,input,4,options);
    CHECK(regular && live && regular->ids==live->ids && regular->logits==live->logits);
    CHECK(count.calls==4 && !live->stopped && live->kv_bytes==regular->kv_bytes);
    options.stop_id=260;
    auto eos=cpu::run(store,input,4,options);
    CHECK(eos && eos->stopped && eos->ids.empty() && count.calls==4);
    options.stop_id.reset();
    count.accept=false;
    failed(cpu::run(store,input,4,options),"sink_rejected");
    CHECK(count.calls==5);
    count.accept=true;
    std::stop_source stop;
    count.halt=&stop;
    failed(cpu::run(store,input,4,options,stop.get_token()),"cancelled");
    CHECK(count.calls==6 && count.previous==source->reads);
    failed(cpu::run(store,input,4,options,stop.get_token()),"cancelled");
    CHECK(count.calls==6);
    CHECK(!store.stats().live && !store.stats().slots);
}
struct Buffer final : api::ByteSinkV1 {
    std::array<char,5> output{};
    std::size_t used{};
    api::Prepared* reenter{};
    bool append(std::string_view part) noexcept override {
        if (reenter) {
            failed(reenter->answer("X",1),"busy");
            failed(reenter->stream("X",1,*this),"busy");
        }
        CHECK(part.size()==1 && used<output.size());
        output[used++]=part.front();
        return true;
    }
};
struct Refuse final : api::ByteSinkV1 {
    unsigned seen{};
    bool append(std::string_view) noexcept override { return ++seen!=2; }
};
void pieces() {
    auto model=prepare(std::make_shared<Source>());
    auto regular=model->answer("X",3);
    CHECK(regular && regular->output=="AAA");
    for (int i=0;i<3;++i) {
        Buffer bytes;
        bytes.reenter=model.get();
        failed(model->stream("X",0,bytes),"invalid_request");
        failed(model->stream("",1,bytes),"invalid_prompt");
        failed(model->stream("X",6,bytes),"context_exceeded");
        CHECK(bytes.used==0);
        auto live=model->stream("X",3,bytes);
        CHECK(live && live->ids==regular->ids && live->output==regular->output);
        CHECK(std::string_view(bytes.output.data(),bytes.used)==regular->output);
        Refuse reject;
        failed(model->stream("X",3,reject),"sink_rejected");
        CHECK(reject.seen==2);
        clean(*model);
        auto next=model->answer("X",3);
        CHECK(next && next->output=="AAA" && bytes.used==3 && reject.seen==2);
    }
}
struct Pause final : api::ByteSinkV1 {
    std::binary_semaphore entered{0},release{0};
    std::atomic<unsigned> calls{};
    bool append(std::string_view part) noexcept override {
        if (part!="A" || ++calls!=1) return false;
        entered.release();
        return release.try_acquire_for(8s);
    }
};
void concurrent() {
    auto model=prepare(std::make_shared<Source>());
    for (unsigned steps:{1U,4U,1U,5U}) {
        Pause sink;
        std::stop_source stop;
        api::Result reply;
        std::jthread caller([&]{reply=model->stream("X",steps,sink,stop.get_token());});
        CHECK(sink.entered.try_acquire_for(8s));
        CHECK(model->snapshot().phase==api::Phase::running);
        failed(model->answer("X",2),"busy");
        failed(model->stream("X",2,sink),"busy");
        CHECK(stop.request_stop());
        sink.release.release();
        caller.join();
        failed(reply,"cancelled");
        CHECK(sink.calls==1);
        clean(*model);
        auto next=model->answer("X",2);
        CHECK(next && next->output=="AA" && sink.calls==1);
    }
}
struct Change final : api::ByteSinkV1 {
    Source& reader;
    int calls{};
    explicit Change(Source& src) : reader(src) {}
    bool append(std::string_view) noexcept override {
        ++calls;
        reader.changed=true;
        return true;
    }
};
void retired() {
    auto src=std::make_shared<Source>();
    auto model=prepare(src);
    Change sink(*src);
    failed(model->stream("X",4,sink),"model_source_changed");
    CHECK(sink.calls==1);
    auto sample=model->snapshot();
    CHECK(sample.phase==api::Phase::retired && !sample.payload.live && !sample.payload.slots);
    src->changed=false;
    failed(model->stream("X",1,sink),"model_retired");
    failed(model->answer("X",2),"model_retired");
    CHECK(sink.calls==1);
}
void group(int id) {
    switch(id) {
    case 1: tokens();break;
    case 2: pieces();break;
    case 3: concurrent();break;
    case 4: retired();break;
    default:CHECK(false);
    }
}
} // namespace

int main(int argc,char** argv) {
    if (argc<2) return 2;
    std::ifstream input(argv[1],std::ios::binary);
    payload.assign(std::istreambuf_iterator<char>(input),std::istreambuf_iterator<char>());
    if (payload.empty()) return 2;
    return test::run(argc-1,argv+1,4,group);
}

#include "titan/prepared.hpp"
#include "../assertions.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iterator>
#include <memory>
#include <semaphore>
#include <span>
#include <thread>
#include <vector>

namespace {
namespace api=titan::completion::v1;
namespace wt=titan::weights::v1;
namespace cat=titan::catalog::v1;
namespace nx=nexus::next::v1;
using E=cat::Error;
using namespace std::chrono_literals;

struct Gate final {
    std::atomic<bool> hold{},changed{};
    std::binary_semaphore entered{0},release{0};
};
class Reader final : public cat::SourceV1 {
    cat::Memory data_;
public:
    Gate gate{};
    std::atomic<unsigned> reads{};
    explicit Reader(std::span<const std::byte> data): data_(data) {}
    cat::Count extent() const noexcept override { return data_.extent(); }
    E verify() const noexcept override { return gate.changed ? E::model_source_changed : E::ok; }
    E read(cat::Count offset,std::span<std::byte> out) noexcept override {
        ++reads;
        if (gate.hold.exchange(false)) {
            gate.entered.release();
            if (!gate.release.try_acquire_for(10s)) return E::model_file_io_error;
        }
        return data_.read(offset,out);
    }
};

template<class T>
void failed(const T& result,std::string_view why) {
    CHECK(!result);
    CHECK(api::reason(result.error())==why);
}
wt::Store attach(const std::shared_ptr<Reader>& src) {
    auto r=wt::Store::attach(src,wt::Options{257,1});
    CHECK(r);
    return std::move(*r);
}

void startup(std::span<const std::byte> data) {
    failed(api::prepare(wt::Store{}),"store_closed");
    auto reader=std::make_shared<Reader>(data);
    std::stop_source early;
    early.request_stop();
    failed(api::prepare(attach(reader),{},early.get_token()),"cancelled");
    api::Options opt;
    opt.policy=static_cast<nx::TextBuffer>(99);
    failed(api::prepare(attach(reader),opt),"invalid_text_policy");
    opt={};
    opt.bytes=1;
    failed(api::prepare(attach(reader),opt),"budget_exhausted");
    opt={};
    opt.reduce=nullptr;
    failed(api::prepare(attach(reader),opt),"invalid_limits");
    auto input=attach(reader);
    reader->gate.changed=true;
    failed(api::prepare(std::move(input)),"model_source_changed");
    CHECK(!input.catalog() && reader.use_count()==1);
}

void check_answer(const api::Result& result) {
    CHECK(result && result->ids==std::vector<api::Token>{260,260,260});
    CHECK(result->output=="AAA" && result->input_tokens==3 && !result->stopped);
    CHECK(result->kv_bytes==80);
}
void owned(std::span<const std::byte> data) {
    for (auto buffer:{nx::TextBuffer::small,nx::TextBuffer::estimate,nx::TextBuffer::small}) {
        for (auto reduce:{api::cpu::num::ordered,api::cpu::num::fused,api::cpu::num::ordered}) {
            auto source=std::make_shared<Reader>(data);
            std::weak_ptr<Reader> witness=source;
            auto store=attach(source);
            const auto before=source->reads.load();
            api::Options opts;
            opts.reduce=reduce;opts.policy=buffer;
            auto loaded=api::prepare(std::move(store),opts);
            CHECK(loaded && !store.catalog() && source->reads>before);
            auto& model=**loaded;
            source.reset();
            CHECK(!witness.expired());
            auto info=model.snapshot();
            CHECK(info.phase==api::Phase::idle && info.vocabulary==261 && info.context==8);
            CHECK(info.payload.peak && info.payload.peak<=257 && !info.payload.live && !info.payload.slots);
            check_answer(model.answer("X",3));
            failed(model.answer("X",6),"context_exceeded");
            failed(model.answer("",3),"invalid_prompt");
            failed(model.answer("X",0),"invalid_request");
            failed(model.answer("X",257),"invalid_request");
            failed(model.answer("\xff",1),"invalid_utf8");
            std::stop_source stopped;stopped.request_stop();
            failed(model.answer("X",3,stopped.get_token()),"cancelled");
            check_answer(model.answer("X",3));
            info=model.snapshot();
            CHECK(!info.payload.live && !info.payload.slots && info.phase==api::Phase::idle);
            loaded->reset();
            CHECK(witness.expired());
        }
    }
}
void contend(std::span<const std::byte> data) {
    auto reader=std::make_shared<Reader>(data);
    auto owner=api::prepare(attach(reader));
    CHECK(owner);
    auto& model=**owner;
    for (int index=0;index<8;++index) {
        reader->gate.hold=true;
        std::stop_source source;
        api::Result first;
        std::jthread worker([&] {first=model.answer("X",3,source.get_token());});
        CHECK(reader->gate.entered.try_acquire_for(10s));
        CHECK(model.snapshot().phase==api::Phase::running);
        const auto before=reader->reads.load();
        failed(model.answer("B",1),"busy");
        CHECK(reader->reads==before);
        if (index%2==0) source.request_stop();
        reader->gate.release.release();
        worker.join();
        if (index%2==0) failed(first,"cancelled");
        else check_answer(first);
        auto info=model.snapshot();
        CHECK(!info.payload.live && !info.payload.slots && info.phase==api::Phase::idle);
        check_answer(model.answer("X",3));
    }
}
void retired(std::span<const std::byte> data) {
    auto reader=std::make_shared<Reader>(data);
    auto owner=api::prepare(attach(reader));
    CHECK(owner);
    auto& model=**owner;
    check_answer(model.answer("X",3));
    reader->gate.changed=true;
    failed(model.answer("X",3),"model_source_changed");
    const auto n=reader->reads.load();
    reader->gate.changed=false;
    failed(model.answer("X",3),"model_retired");
    CHECK(reader->reads==n);
    const auto info=model.snapshot();
    CHECK(info.phase==api::Phase::retired && !info.payload.live && !info.payload.slots);
    owner->reset();
    CHECK(reader.use_count()==1);
}
std::vector<char> payload;
void group(int id) {
    auto data=std::as_bytes(std::span(payload));
    switch(id) {
    case 1: startup(data);break;
    case 2: owned(data);break;
    case 3: contend(data);break;
    case 4: retired(data);break;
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

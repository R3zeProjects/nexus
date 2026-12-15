#include "fixture.hpp"

#include <atomic>
#include <thread>

namespace {
using namespace dense_test;
using S=cc::Error;
using T=wt::Error;

struct Meter final : cc::SourceV1 {
    Bytes bytes;
    U read_count{},fail_call{},stop_call{},change_after{};
    std::stop_source stop;
    explicit Meter(const Image& f):bytes(f.bytes()) {}
    U extent() const noexcept override {return bytes.size();}
    S verify() const noexcept override {
        return change_after && read_count>=change_after ? S::model_source_changed : S::ok;
    }
    S read(U at,std::span<B> out) noexcept override {
        ++read_count;
        if (read_count==fail_call) return S::model_file_io_error;
        if (read_count==stop_call) stop.request_stop();
        return cc::Memory(bytes).read(at,out);
    }
};
struct Allocator final : std::pmr::memory_resource {
    bool fail=false;
    U live=0;
    void* do_allocate(std::size_t n,std::size_t a) override {
        if (fail) throw std::bad_alloc();
        auto* p=std::pmr::new_delete_resource()->allocate(n,a);
        live+=n;
        return p;
    }
    void do_deallocate(void* p,std::size_t n,std::size_t a) override {
        live-=n;
        std::pmr::new_delete_resource()->deallocate(p,n,a);
    }
    bool do_is_equal(const std::pmr::memory_resource& r) const noexcept override {return this==&r;}
};
struct Rig final {
    std::shared_ptr<Meter> meter;
    std::shared_ptr<Allocator> allocator=std::make_shared<Allocator>();
    wt::Store store;
    explicit Rig(const Image& f=Image{}):meter(std::make_shared<Meter>(f)) {
        auto s=wt::Store::attach(meter,{143,1,{},allocator});
        CHECK(s);
        store=std::move(*s);
        meter->read_count=0;
    }
    void idle() const {
        CHECK(store.stats().live==0 && store.stats().slots==0 && allocator->live==0);
    }
};
void wrapped(const q::Result<q::Report>& r,T error) {
    failure(r,E::storage);
    CHECK(r.error().storage.code==error);
}
void plan() {
    Rig r;
    r.meter->fail_call=1;
    const auto p=q::evaluate(r.store,{1},false);
    CHECK(p && !p->scan && p->model->entries().size()==27);
    CHECK(p->budget.work_bytes==7184);
    failure(q::evaluate(r.store,{1,7183},true),E::budget_exhausted);
    failure(q::evaluate(r.store,{32769},true),E::context_exceeded);
    failure(q::evaluate(r.store,{1,7184,1},true),E::weight_limit);
    CHECK(r.store.stats().peak==0 && r.meter->read_count==0);
    r.idle();
    r.store.reset();
    wrapped(q::evaluate(r.store,{1},false),T::store_closed);
    Image f;f.dims.c=0;
    Rig other(f);
    failure(q::evaluate(other.store,{1},true),E::invalid_metadata);
    CHECK(other.meter->read_count==0);
}
W reference(W x,std::span<const B> bytes) {
    for (B b:bytes) {
        x^=std::to_integer<W>(b);
        for (unsigned k=0;k<8;++k) x=x%2 ? (x/2)^0xedb88320U : x/2;
    }
    return x;
}
void match(bool separate,bool plain) {
    Image f(2,separate);
    if (plain) {
        for (auto& t:f.tensors) t.type=0;
    }
    auto store=f.store(267);
    const auto raw=f.bytes();
    const auto r=q::evaluate(store,{17},true);
    CHECK(r && r->scan && r->scan->checksum.size()==f.tensors.size());
    const auto& report=*r->scan;
    U n=0,windows=0,peak=0,end=store.catalog()->header().data_offset;
    bool padding=false;
    W crc=UINT32_MAX;
    for (std::size_t i=0;i<f.tensors.size();++i) {
        const auto& t=f.tensors[i];
        const auto& d=r->model->entries()[i].data;
        padding|=end!=d.start;
        end=d.start+d.bytes;
        const U bytes=t.bytes(),rows=std::max(t.rows,1U),width=bytes/rows,group=267/width;
        const auto slice=std::span(raw).subspan(d.start,bytes);
        CHECK(report.checksum[i]==~reference(UINT32_MAX,slice));
        crc=reference(crc,slice);
        windows+=(rows+group-1)/group;
        peak=std::max(peak,std::min(bytes,group*width));
        n+=bytes;
    }
    CHECK(padding!=plain);
    CHECK(report.bytes==n && report.crc32==~crc && report.windows==windows);
    CHECK(report.peak==peak && store.stats().peak==peak && store.stats().live==0);
    const auto generic=wt::scan(store,257);
    CHECK(generic && generic->crc32==report.crc32 && generic->bytes==n);
}
void scanning() {
    for (bool separate:{false,true}) for (bool plain:{false,true}) match(separate,plain);
}
void replace() {
    Rig r;
    auto a=q::evaluate(r.store,{1},true);
    q::Request policy{1};
    policy.rows=q::Rows::single;
    auto b=q::evaluate(r.store,policy,true);
    auto c=q::evaluate(r.store,{1},true);
    CHECK(a && a->scan && b && b->scan && c && c->scan);
    CHECK(a->scan->windows<b->scan->windows && a->scan->windows==c->scan->windows);
    CHECK(a->scan->checksum==b->scan->checksum && b->scan->checksum==c->scan->checksum);
    CHECK(a->scan->crc32==b->scan->crc32 && b->scan->crc32==c->scan->crc32);
    U rows=0;
    for (const auto& e:b->model->entries()) rows+=e.data.rows;
    CHECK(rows==b->scan->windows && b->scan->peak==128);
    r.idle();
}
void failures() {
    Rig r;
    r.meter->fail_call=2;
    auto failed=q::evaluate(r.store,{1},true);
    wrapped(failed,T::source);
    CHECK(failed.error().storage.cause==S::model_file_io_error && r.meter->read_count==2);
    r.idle();
    auto held=r.store.read("output.weight",{0,34});
    CHECK(held);
    wrapped(q::evaluate(r.store,{1},true),T::budget_exhausted);
    CHECK(r.store.stats().slots==1 && r.store.stats().live==34);
    held->reset();
    CHECK(q::evaluate(r.store,{1},true));
    r.idle();
    r.meter->change_after=r.meter->read_count+3;
    auto stale=q::evaluate(r.store,{1},true);
    wrapped(stale,T::source);
    CHECK(stale.error().storage.cause==S::model_source_changed);
    wrapped(q::evaluate(r.store,{1},false),T::source);
    r.idle();
}
void interrupted() {
    Rig r;
    std::stop_source cancel;cancel.request_stop();
    failure(q::evaluate(r.store,{1},true,cancel.get_token()),E::cancelled);
    CHECK(r.meter->read_count==0);
    r.meter->stop_call=2;
    failure(q::evaluate(r.store,{1},true,r.meter->stop.get_token()),E::cancelled);
    CHECK(r.meter->read_count==2);
    r.idle();
    r.allocator->fail=true;
    wrapped(q::evaluate(r.store,{1},true),T::allocation_failed);
    r.idle();
    r.allocator->fail=false;
    CHECK(q::evaluate(r.store,{1},true));
    r.idle();
}
void concurrent() {
    auto s=Image().store(512);
    const auto expected=q::evaluate(s,{1},true);
    CHECK(expected && expected->scan);
    std::atomic<int> count{};
    {
        std::jthread workers[4];
        for (auto& worker:workers) worker=std::jthread([&]{
            q::Request request{2};
            request.rows=q::Rows::single;
            for (int i=0;i<4;++i) {
                const auto x=q::evaluate(s,request,true);
                if (x && x->scan && x->scan->crc32==expected->scan->crc32 &&
                    x->scan->checksum==expected->scan->checksum) ++count;
            }
        });
    }
    CHECK(count==16 && s.stats().peak<=512 && s.stats().live==0 && s.stats().slots==0);
}
void group(int n) {
    switch (n) {
    case 1:plan();break;case 2:scanning();break;case 3:replace();break;
    case 4:failures();break;case 5:interrupted();break;case 6:concurrent();break;
    default:CHECK(false);
    }
}
}
int main(int n,char** v) {return test::run(n,v,6,group);}

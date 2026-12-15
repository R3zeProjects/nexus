#include "fixture.hpp"
#include "titan/ple_read.hpp"
#include "titan/numeric.hpp"

#include <algorithm>
#include <cfenv>

namespace {
using namespace sample;
namespace p=titan::ple::v1;
constexpr U high=160003584-176;
struct Access final {U at,length;};

// A small metadata prefix plus deterministic blocks on demand. No large allocation or model file.
struct Virtual final : cc::SourceV1 {
    Bytes header;
    U base;
    std::array<Access,64> seen{};
    U count{},fault_at{},cancel_at{},change_at{},nan_at{};
    std::stop_source stop;
    explicit Virtual(U first,V change={}) : header(ple_fixture::header(change,first).raw),base(first) {}
    U extent() const noexcept override {return header.size()+(base+176)*96;}
    cc::Error verify() const noexcept override {
        return change_at && count==change_at?cc::Error::model_source_changed:cc::Error::ok;
    }
    cc::Error read(U pos,std::span<B> out) noexcept override {
        if (pos<header.size()) return cc::Memory(header).read(pos,out);
        pos-=header.size();
        if (count==seen.size() || pos%24 || out.size()%24 || pos%96+out.size()>96)
            return cc::Error::invalid_offset;
        seen[count++]={pos,out.size()};
        if (count==fault_at) return cc::Error::short_read;
        if (count==cancel_at) stop.request_stop();
        for (U j=0;j<out.size();j+=24) {
            auto block=out.subspan(j,24);
            std::ranges::fill(block,B{0});
            block[1]=count==nan_at?B{0x7c}:B{0x38}; // infinity or 0.5
            block[3]=B{0xbc}; // -1
            for (U i=0;i<32;++i) {
                const auto code=((pos+j)/24+i)%32;
                block[4+i/8]|=B((code>>4)<<(i%8));
                block[8+i%16]|=B((code&15)<<(i/16*4));
            }
        }
        return cc::Error::ok;
    }
};
wt::Store attach(const std::shared_ptr<Virtual>& src,U window=96) {
    auto store=wt::Store::attach(src,{window,1});
    CHECK(store && src->count==0);
    return std::move(*store);
}
void free_slots(const wt::Store& s) {CHECK(!s.stats().live && !s.stats().slots);}
void rejected(const p::ReadResult& r,V why) {CHECK(!r && r.error()==why);}
void windows() {
    for (U capacity:{24U,47U,48U,72U,95U,96U,1048576U}) {
        auto src=std::make_shared<Virtual>(high);
        auto store=attach(src,capacity);
        const auto result=p::read(store,4,std::array<W,2>{3,1});
        CHECK(result && result->payload_bytes==1536);
        CHECK(result->windows==src->count);
        const U span=std::min<U>(96,capacity/24*24);
        CHECK(store.stats().peak==span);
        U n=0;
        for (U h=0;h<16;++h) {
            const U row=result->rows[h];
            CHECK(row>=high+11*h && row<high+11*(h+1));
            for (U offset=0;offset<96;offset+=span) {
                CHECK(n<src->count);
                const auto a=src->seen[n++];
                CHECK(a.at==96*row+offset && a.length==std::min(span,96-offset));
            }
            for (U i=0;i<128;++i) {
                const U code=(4*row+i/32+i%32)%32;
                CHECK(result->values[128*h+i]==float(code)*0.5F-1.F);
            }
        }
        CHECK(n==src->count);free_slots(store);
        auto old=titan::numeric::v1::read_row(store,"per_layer_token_embd.weight",0);
        CHECK(!old && old.error().code==titan::numeric::v1::Error::dimension_limit);
    }
}
void refusals() {
    rejected(p::read(wt::Store{},1),"store_closed");
    for (auto bad:{"pre","overlap"}) {
        auto src=std::make_shared<Virtual>(0,bad);auto store=attach(src);
        CHECK(!p::read(store,1) && src->count==0);free_slots(store);
    }
    auto src=std::make_shared<Virtual>(0);auto small=attach(src,23);
    rejected(p::read(small,1),"window_too_small");
    auto store=attach(src);
    rejected(p::read(store,5),"invalid_id");
    rejected(p::read(store,4,std::array<W,2>{5,2}),"invalid_id");
    rejected(p::read(store,4,std::array<W,3>{1,1,1}),"invalid_history");
    const int original=std::fegetround();
    CHECK(std::fesetround(FE_DOWNWARD)==0);
    rejected(p::read(store,4),"floating_environment");
    CHECK(std::fesetround(original)==0);
    CHECK(src->count==0);free_slots(store);
}
void failures() {
    for (U edge:{1U,7U,16U}) {
        auto src=std::make_shared<Virtual>(high);auto store=attach(src);
        src->fault_at=edge;rejected(p::read(store,4),"short_read");
        CHECK(src->count==edge);free_slots(store);
        src->count=src->fault_at=0;src->change_at=edge;
        rejected(p::read(store,4),"model_source_changed");
        CHECK(src->count==edge);free_slots(store);
        src->count=src->change_at=0;src->nan_at=edge;
        rejected(p::read(store,4),"nonfinite_weight");
        CHECK(src->count==edge);free_slots(store);
        src->count=src->nan_at=0;CHECK(p::read(store,4));free_slots(store);
    }
}
void cancellation() {
    auto src=std::make_shared<Virtual>(high);auto store=attach(src);
    std::stop_source before;before.request_stop();
    rejected(p::read(store,4,{},before.get_token()),"cancelled");CHECK(!src->count);
    src->cancel_at=16;
    rejected(p::read(store,4,{},src->stop.get_token()),"cancelled");
    CHECK(src->count==16);free_slots(store);
    auto held=store.read("per_layer_token_embd.weight",{0,24});CHECK(held);
    rejected(p::read(store,4),"budget_exhausted");
    held->reset();free_slots(store);
    const auto result=p::read(store,4);
    store.reset();CHECK(result && result->values.size()==2048);
}
void group(int id) {
    switch (id) {
    case 1:windows();break;case 2:refusals();break;case 3:failures();break;
    case 4:cancellation();break;default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,4,group); }

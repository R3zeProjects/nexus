#include "fixture.hpp"
#include "titan/ple_project.hpp"

#include <algorithm>
#include <cfenv>

namespace {
using namespace sample;
namespace p=titan::ple::v1;
constexpr U table=160003584ULL*96, matrix=8192*1408, total=10240*1408;

// The 15 GB table is virtual. Every matrix row selects one known coordinate.
struct Model final : cc::SourceV1 {
    Bytes header;
    U bytes{},calls{},next{},stage{},fault{},cancel{},mutate{};
    bool nan{},rounding{};
    std::stop_source stop;
    explicit Model(V change={}) : header(ple_fixture::header(change,160003584-176,true).raw) {}
    U extent() const noexcept override {return header.size()+table+total+32;}
    cc::Error verify() const noexcept override {
        return mutate && stage==mutate?cc::Error::model_source_changed:cc::Error::ok;
    }
    cc::Error read(U pos,std::span<B> out) noexcept override {
        if (pos<header.size()) return cc::Memory(header).read(pos,out);
        pos-=header.size();++calls;bytes+=out.size();
        stage=pos<table?1:pos<table+matrix?2:3;
        if (stage==fault) return cc::Error::short_read;
        if (stage==cancel) stop.request_stop();
        std::ranges::fill(out,B{0});
        if (pos<table) {
            if (pos%96 || out.size()!=96 || calls>16) return cc::Error::invalid_offset;
            if (rounding) {
                out[0]=B{1};out[1]=B{0x3c};out[8]=out[9]=B{9};
                return cc::Error::ok;
            }
            const B hi=pos/96%2?B{0x3c}:B{0x40}; // row constant: 1 or 2
            for (U j=0;j<96;j+=24) out[j+3]=hi;
        } else {
            pos-=table;
            if (pos!=next || pos+out.size()>total ||
                (pos<matrix && pos+out.size()>matrix)) return cc::Error::invalid_offset;
            next+=out.size();
            // The Store may split its logical window across physical reads mid-block.
            auto put=[&](U at,B b){if (at>=pos && at<next) out[at-pos]=b;};
            for (U at=pos/176*176;at<next;at+=176) {
                if (rounding) {
                    if (at%1408==0) {
                        put(at,B{1});put(at+1,B{0x3c});put(at+4,B{63});
                        put(at+48,B{1});put(at+49,B{2});
                    }
                    continue;
                }
                const U row=at/1408;
                put(at+1,nan && at+176==total ? B{0x7c}:B{0x3c});
                if (at/176%8==(row+(at<matrix?0U:3U))%8) {
                    put(at+4,B{1});put(at+48,B(1+row%15));
                }
            }
        }
        return cc::Error::ok;
    }
};
wt::Store attach(const std::shared_ptr<Model>& src,U window=1048576) {
    auto store=wt::Store::attach(src,{window,1});
    CHECK(store && src->calls==0);return std::move(*store);
}
void free_slots(const wt::Store& store) { CHECK(!store.stats().live && !store.stats().slots); }
void refused(const p::ProjectResult& answer,V why) {
    CHECK(!answer && answer.error()==why);
}
void values() {
    for (U window:{176U,1407U,1048576U}) {
        auto src=std::make_shared<Model>();auto store=attach(src,window);
        auto answer=p::project(store,4,std::array<W,2>{3,1});
        CHECK(answer && answer->key.size()==8192 && answer->value.size()==2048);
        CHECK(src->bytes==16*96+total && src->next==total && answer->payload_bytes==src->bytes);
        CHECK(store.stats().peak==window/176*176);
        free_slots(store);store.reset();
        for (U row=0;row<10240;++row) {
            const bool k=row<8192;
            const auto select=(row+(k?0U:3U))%8;
            const auto value=answer->rows[select*2]%2?1U:2U;
            CHECK((k?answer->key[row]:answer->value[row-8192])==float(value*(1+row%15)));
        }
    }
}
void admission() {
    refused(p::project(wt::Store{},1),"store_closed");
    for (V change:{"hc","width","key","value","type","shape","scale","bias","layer"}) {
        auto src=std::make_shared<Model>(change);auto store=attach(src);
        refused(p::project(store,1),"invalid_ple_projection");
        CHECK(!src->bytes);free_slots(store);
    }
    auto src=std::make_shared<Model>();auto small=attach(src,175);
    refused(p::project(small,1),"window_too_small");
    auto store=attach(src);
    refused(p::project(store,1,{},p::projection_bytes-1),"weight_limit");
    refused(p::project(store,5),"invalid_id");
    refused(p::project(store,1,std::array<W,3>{1,2,3}),"invalid_history");
    std::stop_source stop;stop.request_stop();
    refused(p::project(store,1,{},p::projection_bytes,stop.get_token()),"cancelled");
    const int original=std::fegetround();
    CHECK(std::fesetround(FE_DOWNWARD)==0);
    refused(p::project(store,1),"floating_environment");
    CHECK(std::fesetround(original)==0);
    CHECK(!src->bytes);free_slots(store);
}
void failures() {
    for (U edge:{1U,2U,3U}) {
        auto src=std::make_shared<Model>();auto store=attach(src,total);
        src->fault=edge;refused(p::project(store,1),"short_read");
        CHECK(src->stage==edge);free_slots(store);
        src=std::make_shared<Model>();store=attach(src,total);
        src->cancel=edge;refused(p::project(store,1,{},p::projection_bytes,src->stop.get_token()),"cancelled");
        CHECK(src->stage==edge);free_slots(store);
    }
    auto src=std::make_shared<Model>();auto store=attach(src,total);
    src->mutate=3;refused(p::project(store,1),"model_source_changed");free_slots(store);
    src=std::make_shared<Model>();store=attach(src,total);
    src->nan=true;refused(p::project(store,1),"nonfinite_weight");free_slots(store);
}
void arithmetic() {
    using A=p::Arithmetic;
    auto bad=std::make_shared<Model>();auto rejected=attach(bad);
    refused(p::project(static_cast<A>(255),rejected,1),"invalid_ple_arithmetic");
    refused(p::project(A::scalar074,rejected,1,{},p::projection_bytes-1),"weight_limit");
    CHECK(!bad->calls);free_slots(rejected);
    // x=(1025/1024)*9; w=(1025/1024)*63*[1,2]. Rounding each product
    // before addition raises the nearest output by one binary32 ULP.
    for (int i=0;i<3;++i) {
        auto src=std::make_shared<Model>();src->rounding=true;auto store=attach(src);
        const auto mode=i==2?A::scalar074:A::ordered64;
        const auto out=i?p::project(mode,store,1):p::project(store,1);
        CHECK(out && out->arithmetic==mode);
        const float expected=i==2?1704.323974609375F:1704.3238525390625F;
        CHECK(std::ranges::all_of(out->key,[=](float v){return v==expected;}));
        CHECK(std::ranges::all_of(out->value,[=](float v){return v==expected;}));
        CHECK(out->payload_bytes==src->bytes);free_slots(store);
    }
}
void group(int id) {
    switch (id) {
    case 1:values();break;case 2:admission();break;case 3:failures();break;
    case 4:arithmetic();break;default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,4,group); }

#include "titan/decoder.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <string>

namespace {
namespace d=titan::decoder::v1;
namespace w=titan::weights::v1;
using E=d::Error;
using IDs=std::vector<std::uint32_t>;
const IDs prompt{1,259,91};
const IDs expected{260,260,260};
std::string root;
unsigned storage=8;
unsigned hidden() { return storage==10 || storage==11 || storage==12 || storage==13 || storage==14 ? 256U : 32U; }
unsigned unit(d::View name) {
    if (storage==14) return 210U;
    if (storage==13) return 176U;
    if (storage==12) return 144U;
    if (storage==11) return 110U;
    if (storage==10) return 84U;
    if (name=="mixed" || storage==8) return 34U;
    if (storage==7) return 24U;
    return storage==6 ? 22U : storage==2 ? 18U : 20U;
}

w::Store model(const char* variant,std::uint64_t cap=1048576) {
    w::Options opts{};
    opts.bytes=cap;
    auto owner=w::Store::open(root+"/"+variant+".gguf",opts);
    CHECK(owner);
    return std::move(*owner);
}
void clear(const w::Store& s) {
    CHECK(!s.stats().live && !s.stats().slots && s.stats().peak<=s.capacity());
}
void same(const d::Reply& ref,const d::Result& got) {
    CHECK(got && got->ids==expected && got->logits.size()==261 && !got->stopped);
    CHECK(got->workspace_bound_bytes==ref.workspace_bound_bytes+128);
    CHECK(got->kv_bytes==ref.kv_bytes && got->forwarded_tokens==ref.forwarded_tokens);
    for (unsigned i=0;i<261;++i)
        CHECK(std::bit_cast<unsigned>(got->logits[i])==std::bit_cast<unsigned>(ref.logits[i]));
}
void content() {
    auto dense=model("dense");
    const auto ref=d::run(dense,prompt,3);
    CHECK(ref && ref->ids==expected && ref->logits.size()==261);
    CHECK(ref->workspace_bound_bytes==4*(16*32+6*hidden()+2*261+256)+8*5 && ref->kv_bytes==8*32*5);
    for (auto variant:{"quant","mixed"}) {
        for (auto cap:{unit(variant),2*unit(variant)+1,1048576U}) {
            auto owner=model(variant,cap);
            const auto count=[&](unsigned code) {
                unsigned total=0;
                for (const auto& entry:owner.catalog()->entries()) total+=entry.code==code;
                return total;
            };
            const bool mix=d::View(variant)=="mixed";
            const auto want=[&](unsigned code) {
                if (storage==10 || storage==11 || storage==12 || storage==13 || storage==14) {
                    if (code==storage) return 1U;
                    if (code==10 || code==11 || code==12 || code==13 || code==14) return 0U;
                    if (!mix) return 0U;
                    return code==6 || code==7 ? 1U : 2U;
                }
                if (code==10 || code==11 || code==12 || code==13 || code==14) return 0U;
                if (!mix) return code==storage ? 9U : 0U;
                if (code==8) return 2U;
                if (code==6 && storage==7) return 1U;
                return code<=storage && storage!=8 ? 2U : 0U;
            };
            for (auto type:{2U,3U,6U,7U,8U,10U,11U,12U,13U,14U}) CHECK(count(type)==want(type));
            CHECK(count(0)+count(2)+count(3)+count(6)+count(7)+count(8)+count(10)+count(11)+count(12)+count(13)+count(14)==12);
            for (auto reduce:{d::num::ordered,d::num::fused}) {
                d::Options opts{};
                opts.reduce=reduce;
                same(*ref,d::run(owner,prompt,3,opts));
                clear(owner);
            }
        }
    }
}
void fails(const d::Result& reply,E error,d::View reason) {
    CHECK(!reply && reply.error().code==error && d::reason(reply.error())==reason);
}
void limits() {
    for (auto variant:{"quant","mixed"}) {
        auto owner=model(variant);
        d::Options opts{};
        opts.bytes=4*(16*32+6*hidden()+2*261+256)+8*5+128+8*32*5-1;
        fails(d::run(owner,prompt,3,opts),E::budget_exhausted,"budget_exhausted");
        CHECK(!owner.stats().peak);
        ++opts.bytes;
        const auto r=d::run(owner,prompt,3,opts);
        CHECK(r && r->ids==expected && r->kv_bytes+r->workspace_bound_bytes==opts.bytes);
        clear(owner);
        auto narrow=model(variant,unit(variant)-1);
        fails(d::run(narrow,prompt,3),E::numeric,"window_too_small");
        clear(narrow);
    }
}
void invalid() {
    for (auto variant:{"norm","other"}) {
        auto owner=model(variant);
        fails(d::run(owner,prompt,3),E::unsupported_layout,"unsupported_layout");
        CHECK(!owner.stats().peak);
    }
    fails(d::run(model("shape"),prompt,3),E::invalid_tensor,"invalid_tensor");
    auto broken=model("bad",unit("bad"));
    fails(d::run(broken,prompt,3),E::numeric,"nonfinite_weight");
    clear(broken);
    if (storage==3 || storage==7 || storage==10 || storage==12 || storage==13) {
        auto bias=model("bad-offset",unit("bad-offset"));
        fails(d::run(bias,prompt,3),E::numeric,"nonfinite_weight");
        clear(bias);
    }
}
class Stop final : public d::TokenSinkV1 {
public:
    std::stop_source flag;
    unsigned calls{};
    bool write(d::Token token) noexcept override {
        ++calls;
        flag.request_stop();
        return token==260;
    }
};
void recovery() {
    auto s=model("quant",unit("quant")+1);
    Stop stop;
    d::Options opts{};
    opts.sink=&stop;
    fails(d::run(s,prompt,3,opts,stop.flag.get_token()),E::cancelled,"cancelled");
    CHECK(stop.calls==1);
    clear(s);
    const auto next=d::run(s,prompt,3);
    CHECK(next && next->ids==expected && !next->reused_tokens);
    clear(s);
}
void group(int id) {
    switch(id) {
    case 1: content(); break;
    case 2: limits(); break;
    case 3: invalid(); break;
    case 4: recovery(); break;
    }
}
} // namespace
int main(int argc,char** argv) {
    if (argc<2) return 2;
    root=argv[1];
    const auto mode=argc>=3 ? d::View(argv[2]) : d::View{};
    if (mode=="q4") storage=2;
    if (mode=="q41") storage=3;
    if (mode=="q5") storage=6;
    if (mode=="q51") storage=7;
    if (mode=="q2k") storage=10;
    if (mode=="q3k") storage=11;
    if (mode=="q4k") storage=12;
    if (mode=="q5k") storage=13;
    if (mode=="q6k") storage=14;
    const int skip=storage==8 ? 1 : 2;
    return test::run(argc-skip,argv+skip,4,group);
}

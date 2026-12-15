#include "fixture.hpp"
#include "titan/ple_gate.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
using namespace sample;
namespace p=titan::ple::v1;
using A=p::Arithmetic;

// All input coordinates and all projected coordinates equal 1. Only hidden
// varies across streams. This makes a mistaken global RMS or broadcast visible.
wt::Store model(V change={}) {
    auto w=ple_fixture::header(change,0,true,true);
    const U start=w.raw.size();
    w.raw.resize(start+176*96+10240*1408);
    for (U j=0;j<176*96;j+=24) w.raw[start+j+3]=B{0x3c};
    for (U i=0;i<10240;++i) {
        const auto j=start+176*96+i*1408;
        w.raw[j+1]=B{0x3c};w.raw[j+4]=B{1};w.raw[j+48]=B{1};
    }
    for (U i=0;i<3*8192;++i) {
        if (i==3*8192-1 && change=="nan") w.put(std::numeric_limits<float>::quiet_NaN());
        else if (i==0 && change=="gate_overflow") w.put(std::numeric_limits<float>::max());
        else w.put(i<2*8192?1.F:float(1+i/2048-8));
    }
    return open(std::make_shared<Source>(std::move(w.raw)),1048576);
}
void rejected(const p::GateResult& r,V why) { CHECK(!r && r.error()==why); }
void values() {
    auto store=model();
    std::array<float,8192> x{};
    for (U i=0;i<2048;++i) {
        x[i]=1.F;x[2048+i]=-1.F;x[6144+i]=1.0e-14F;
    }
    for (A arithmetic:{A::ordered64,A::scalar074}) {
        const auto r=p::gate(store,4,x,{},arithmetic);
        CHECK(r && r->arithmetic==arithmetic && r->payload_bytes==14517760);
        CHECK(r->gates[0]>0.99F && r->gates[1]<0.01F);
        CHECK(r->gates[2]==0.5F);
        CHECK(r->gates[3]==1.F/(1.F+std::exp(-0.001F)));
        CHECK(r->gated.size()==8192 && r->normalized.size()==8192);
        for (U i=0;i<8192;++i) {
            const double g=r->gates[i/2048];
            CHECK(r->gated[i]==g);
            const double expected=g*double(i/2048+1)/std::sqrt(g*g+1.0e-6);
            CHECK(std::abs(r->normalized[i]-expected)<1.0e-6);
        }
        CHECK(!store.stats().live && !store.stats().slots);
    }
}
void admission() {
    std::array<float,8193> data{};
    const auto x=std::span(data).first(8192);
    auto store=model();
    rejected(p::gate(store,1,{}),"invalid_ple_hidden");
    rejected(p::gate(store,1,data),"invalid_ple_hidden");
    rejected(p::gate(store,1,x.first(8191)),"invalid_ple_hidden");
    rejected(p::gate(store,1,x,{},A::ordered64,p::gate_bytes-1),"weight_limit");
    rejected(p::gate(store,1,x,{},static_cast<A>(255)),"invalid_ple_arithmetic");
    rejected(p::gate(store,5,x),"invalid_id");
    std::stop_source stop;stop.request_stop();
    rejected(p::gate(store,1,x,{},A::scalar074,p::gate_bytes,stop.get_token()),"cancelled");
    data[8191]=std::numeric_limits<float>::infinity();
    rejected(p::gate(store,1,x),"nonfinite_input");
    data[8191]=std::numeric_limits<float>::max();
    rejected(p::gate(store,1,x),"nonfinite_accumulator");
    CHECK(!store.stats().peak);
    data[8191]=0;
    for (V change:{"norm","epsilon","f16","size"}) {
        auto wrong=model(change);
        rejected(p::gate(wrong,1,x),"invalid_ple_norm");
        CHECK(!wrong.stats().peak);
    }
}
void failures() {
    std::array<float,8192> x{};
    auto store=model("nan");
    rejected(p::gate(store,1,x),"nonfinite_weight");
    CHECK(!store.stats().live && !store.stats().slots);
    store=model("gate_overflow");x[0]=1.F;
    rejected(p::gate(store,1,x),"nonfinite_accumulator");
    CHECK(!store.stats().live && !store.stats().slots);
    store=model();const auto result=p::gate(store,1,x);store.reset();
    CHECK(result && result->normalized.size()==8192);
}
void group(int id) {
    switch (id) {
    case 1:values();break;case 2:admission();break;case 3:failures();break;default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,3,group); }

#include "fixture.hpp"
#include "titan/ple_step.hpp"
#include "titan/ple_residual.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
using namespace sample;
namespace p=titan::ple::v1;
using A=p::Arithmetic;
constexpr auto n=p::conv_channels;

std::shared_ptr<Source> fixture(V change={}) {
    auto w=ple_fixture::header(change,0,true,true,true);
    const U start=w.raw.size();
    w.raw.resize(start+176*96+10240*1408);
    for (U j=0;j<176*96;j+=24) w.raw[start+j+3]=B{0x3c};
    for (U i=0;i<10240;++i) {
        const auto j=start+176*96+i*1408;
        w.raw[j+1]=B{0x3c};w.raw[j+4]=B{1};w.raw[j+48]=B{1};
    }
    for (U i=0;i<3*n;++i) w.put(1.F);
    for (U i=0;i<n;++i) {
        w.put(i%2?-0.25F:0.25F);w.put(0.5F);w.put(-0.75F);
        w.put(i+1==n && change=="conv_nan" ? std::numeric_limits<float>::quiet_NaN() : 1.F);
    }
    return std::make_shared<Source>(std::move(w.raw));
}

void values() {
    auto store=open(fixture(),1407);
    std::vector<float> state(p::conv_state_values,-0.5F),hidden(n,1.F);
    std::fill_n(hidden.begin()+2048,2048,-1.F);
    const std::array<p::Id,2> ids={4,2};
    const auto g=p::gate(store,1,hidden,ids,A::scalar074);
    CHECK(g);
    const auto c=p::convolve(store,g->normalized,state);
    CHECK(c);
    const auto expected=p::residual(hidden,g->gated,c->activated);
    CHECK(expected);
    const auto r=p::step(store,1,hidden,ids,state,{A::scalar074,p::step_bytes});
    CHECK(r && r->payload_bytes==14648832 && r->arithmetic==A::scalar074);
    CHECK(r->rows==g->rows && r->gates==g->gates && r->updated_hidden==*expected);
    CHECK(r->conv_history==c->history && r->conv_history.size()==p::conv_state_values);
    CHECK(state.front()==-0.5F && state.back()==-0.5F && hidden.front()==1.F && hidden.back()==1.F);
    CHECK(!store.stats().live && !store.stats().slots);
    store.reset();
    CHECK(r->updated_hidden.size()==n && r->conv_history.back()==g->normalized.back());
}

void reject(const p::StepResult& r,V why) { CHECK(!r && r.error()==why); }

void admission() {
    auto store=open(fixture(),1024);
    std::vector<float> x(n,1.F),history(p::conv_state_values,0.F);
    reject(p::step(store,1,{}, {},history),"invalid_ple_hidden");
    reject(p::step(store,1,x,{}, {}),"invalid_ple_conv_history");
    reject(p::step(store,1,x,{},history,{A::ordered64,p::step_bytes-1}),"weight_limit");
    reject(p::step(store,1,x,{},history,{static_cast<A>(127),p::step_bytes}),"invalid_ple_arithmetic");
    const std::array<p::Id,3> too_many={1,2,3};
    reject(p::step(store,1,x,too_many,history),"invalid_history");
    reject(p::step(store,5,x,{},history),"invalid_id");
    history[n]=std::numeric_limits<float>::infinity(); // veto even a non-tap input position
    reject(p::step(store,1,x,{},history),"nonfinite_input");
    history[n]=0.F;
    CHECK(!store.stats().peak);
    auto bad=open(fixture("conv_taps"),1024);
    reject(p::step(bad,1,x,{},history),"invalid_ple_conv");
    CHECK(!bad.stats().peak); // do not read 14 MiB of projections before rejecting this
    std::stop_source stop;stop.request_stop();
    reject(p::step(store,1,x,{},history,{},stop.get_token()),"cancelled");
    CHECK(!store.stats().peak);
}

void late_failure() {
    auto store=open(fixture("conv_nan"),1407);
    std::vector<float> x(n,1.F),history(p::conv_state_values,-0.F);
    reject(p::step(store,1,x,{},history),"nonfinite_weight");
    CHECK(store.stats().peak && !store.stats().live && !store.stats().slots);
    CHECK(std::ranges::all_of(history,[](float a){return a==0.F && std::signbit(a);}));
    CHECK(x.front()==1.F && x.back()==1.F);
}

void group(int id) {
    switch (id) {
    case 1:values();break;case 2:admission();break;case 3:late_failure();break;default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,3,group); }

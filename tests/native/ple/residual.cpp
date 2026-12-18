#include "titan/ple_residual.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>

namespace {
namespace p=titan::ple::v1;
using View=std::string_view;
constexpr auto n=p::residual_values;
constexpr float edge=16777216.F;

void values() {
    std::array<float,n> h{},g{},a{};
    for (std::size_t i=0;i<n;++i) {
        const auto stream=float(i/2048);
        h[i]=float(i%19)-stream;
        g[i]=3.F*stream;
        a[i]=float(i%23)/8.F;
    }
    h[0]=1.F;g[0]=edge;a[0]=-edge; // ((hidden+gated)+activated) would round to 0.
    h[1]=-edge;g[1]=edge;a[1]=1.F; // accumulating the three operands in f64 would give 1.
    h[2]=-0.F;g[2]=-0.F;a[2]=-0.F;
    h[3]=0.F;g[3]=-0.F;a[3]=-0.F;
    h[4]=std::numeric_limits<float>::denorm_min();
    g[4]=h[4];a[4]=-h[4];
    const auto r=p::residual(h,g,a);
    CHECK(r && r->size()==n);
    CHECK((*r)[0]==1.F && (*r)[1]==0.F);
    CHECK((*r)[2]==0.F && std::signbit((*r)[2]));
    CHECK((*r)[3]==0.F && !std::signbit((*r)[3]));
    CHECK((*r)[4]==h[4] && (*r)[4]>0.F);
    for (std::size_t i=5;i<n;++i) {
        const float expect=float(i%19)+2.F*float(i/2048)+float(i%23)/8.F;
        CHECK((*r)[i]==expect);
    }
    const auto alias=p::residual(h,h,h);
    CHECK(alias && (*alias)[0]==3.F && h[0]==1.F);
    h[0]=0.F;
    CHECK((*r)[0]==1.F); // output is independent of the borrowed input
}

void rejected(const p::ResidualResult& r,View why) { CHECK(!r && r.error()==why); }

void admission() {
    std::array<float,n> x{};
    std::array<float,n+1> wide{};
    rejected(p::residual({},x,x),"invalid_ple_residual_shape");
    rejected(p::residual(x,std::span(x).first(n-1),x),"invalid_ple_residual_shape");
    rejected(p::residual(x,x,wide),"invalid_ple_residual_shape");
    std::stop_source stop;
    stop.request_stop();
    rejected(p::residual(x,x,x,stop.get_token()),"cancelled");
    const auto original=std::fegetround();
    CHECK(std::fesetround(FE_DOWNWARD)==0);
    const auto r=p::residual(x,x,x);
    CHECK(std::fegetround()==FE_DOWNWARD);
    CHECK(std::fesetround(original)==0);
    rejected(r,"floating_environment");
    CHECK(p::residual(x,x,x));
}

void exceptional() {
    std::array<float,n> finite{},bad{},h{},g{},a{};
    for (const float x:{-std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        bad.back()=x;
        rejected(p::residual(bad,finite,finite),"nonfinite_input");
        rejected(p::residual(finite,bad,finite),"nonfinite_input");
        rejected(p::residual(finite,finite,bad),"nonfinite_input");
    }
    constexpr auto big=std::numeric_limits<float>::max();
    h.back()=-big;g.back()=big;a.back()=big; // exact algebra could cancel; intermediate f32 overflows.
    rejected(p::residual(h,g,a),"nonfinite_accumulator");
    h.back()=-big;g.back()=-big;a.back()=0.F;
    rejected(p::residual(h,g,a),"nonfinite_accumulator");
    h.back()=-big;g.back()=big;a.back()=0.F;
    const auto ok=p::residual(h,g,a);
    CHECK(ok && ok->back()==0.F);
    CHECK(h.back()==-big && g.back()==big && a.back()==0.F);
}

// Test-only binary interface for testing the same linked function against v0.7.4.
// Never linked into the installed worker.
int compare() {
    static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
    std::array<float,n> hidden,gated,activated;
    for (auto * x:{&hidden,&gated,&activated})
        if (std::fread(x->data(),sizeof(float),n,stdin)!=n) return 2;
    if (std::fgetc(stdin)!=EOF || std::ferror(stdin)) return 2;
    const auto r=p::residual(hidden,gated,activated);
    if (!r) return 6;
    return std::fwrite(r->data(),sizeof(float),n,stdout)==n && std::fflush(stdout)==0 ? 0 : 5;
}

void group(int id) {
    switch (id) {
    case 1:values();break;case 2:admission();break;case 3:exceptional();break;default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--compare-074") return compare();
    return test::run(argc,argv,3,group);
}

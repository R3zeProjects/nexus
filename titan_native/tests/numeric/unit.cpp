#include "fixture.hpp"
#include "titan/numeric.hpp"

#include <cfenv>
#include <cmath>
#include <limits>
#include <xmmintrin.h>

namespace {
using namespace sample;
using namespace titan::numeric::v1;
using E=Error;
using F=std::vector<float>;
constexpr float big=std::numeric_limits<float>::max();
constexpr float small=std::numeric_limits<float>::denorm_min();
constexpr float inf=std::numeric_limits<float>::infinity();
constexpr float nan_value=std::numeric_limits<float>::quiet_NaN();

template<class T> void fail(const Result<T>& v,E e) {
    CHECK(!v && v.error().code==e && !reason(v.error()).empty());
}
template<class T> auto bytes(T v) { return std::bit_cast<std::array<B,sizeof(T)>>(v); }
W bits(float f) { return std::bit_cast<W>(f); }

void exhaustive(W code) {
    const unsigned mantissa=code==1 ? 10U : 7U;
    const int bias=code==1 ? 15 : 127;
    for (W i=0;i<65536;++i) {
        const auto got=decode(code,bytes(std::uint16_t(i)));
        const int exp=int((i&32767U)>>mantissa);
        if (exp==bias*2+1) {
            fail(got,E::nonfinite_weight);
            continue;
        }
        const double significand=double(i% (1U<<mantissa))/(1U<<mantissa)+(exp?1:0);
        const double wanted=std::ldexp(significand, (exp?exp:1)-bias);
        CHECK(got && bits(*got)==bits(float(i>=32768?-wanted:wanted)));
    }
}

void scalars() {
    for (float val:{0.F,-0.F,small,-small,big,-big,0x1p-126F,1.5F,-4.125F}) {
        const auto f=decode(0,bytes(val));
        CHECK(f && bits(*f)==bits(val));
    }
    for (W raw:{0xff800000U,0x7f800000U,0x7fc00000U,0xff800001U}) {
        fail(decode(0,bytes(raw)),E::nonfinite_weight);
    }
    fail(decode(0,bytes(std::uint16_t(0))),E::invalid_width);
    fail(decode(30,bytes(0U)),E::invalid_width);
    fail(decode(1,{}),E::invalid_width);
    fail(decode(24,bytes(1U)),E::unsupported_layout);
}

void shapes() {
    for (U cap:{4U,5U,8U,9U,12U,16U,24U,48U}) {
        auto s=open(matrix(0,{3,2},F{1,-2,0.5F,4,-3,-0.5F}),cap);
        auto a=read_row(s,"w",0);
        auto b=read_row(s,"w",1);
        auto y=matvec(s,"w",F{-2,3,4});
        CHECK(y && *y==F{-6,-19});
        CHECK(s.stats().peak<=cap && !s.stats().live);
        s.reset();
        CHECK(a && *a==F{1,-2,0.5F});
        CHECK(b && *b==F{4,-3,-0.5F});
    }
}

void mixed() {
    for (W kind:{1U,30U}) {
        using H=std::vector<std::uint16_t>;
        const H data=kind==1 ? H{0x3c00,0xc000,0x3800,0x8000} : H{0x3f80,0xc000,0x3f00,0x8000};
        auto s=open(matrix(kind,{2,2},data),7);
        auto row=read_row(s,"w",1);
        CHECK(row && (*row)[0]==.5F && bits((*row)[1])==0x80000000U);
        const auto y=matvec(s,"w",F{3,1});
        CHECK(y && *y==F{1,1.5F});
        auto v=open(matrix(kind,{4},data),2);
        auto vec=read_row(v,"w",0);
        CHECK(vec && *vec==F{1,-2,.5F,0});
        fail(matvec(v,"w",*vec),E::invalid_rank);
        fail(read_row(v,"w",1),E::invalid_row);
    }
}

void invalid() {
    auto src=matrix(0,{2,3},F(6));
    auto s=open(src,12);
    fail(read_row(wt::Store{},"w",0),E::store_closed);
    fail(read_row(s,"absent",0),E::unknown_tensor);
    fail(read_row(s,"w",UINT64_MAX),E::invalid_row);
    fail(matvec(s,"w",{}),E::invalid_shape);
    fail(matvec(s,"w",F(3)),E::invalid_shape);
    fail(read_row(open(matrix(0,{2,1,3},F(6)),12),"w",0),E::invalid_rank);
    fail(read_row(open(matrix(24,{4},std::vector<std::int8_t>(4)),12),"w",0),E::unsupported_layout);
    fail(read_row(open(src,3),"w",0),E::window_too_small);
    fail(matvec(s,"w",F(2),{0}),E::invalid_limits);
    fail(read_row(s,"w",0,{max_values+1}),E::invalid_limits);
    fail(matvec(s,"w",F(2),{3,nullptr}),E::invalid_limits);
    fail(read_row(s,"w",0,{2}),E::dimension_limit);
    fail(matvec(open(matrix(0,{3,1},F(3)),12),"w",F(3),{2}),E::dimension_limit);
    CHECK(!s.stats().peak);
    CHECK(matvec(s,"w",F(2),{3}));
}

void rounding() {
    const float midpoint=0x1p-24F;
    const float next=1.0F+0x1p-23F;
    auto s=open(matrix(0,{2,5},F{1,midpoint,next,midpoint,-1,-midpoint,-next,-midpoint,small,0}),7);
    auto y=matvec(s,"w",F{1,1});
    CHECK(y && *y==F{1,1+0x1p-22F,-1,-1-0x1p-22F,small});
    auto c=open(matrix(0,{3,1},F{big,-big,1}),4);
    CHECK(matvec(c,"w",F{2,2,1})==F{1});
}

double invalid_reduction(double,float,float) noexcept { return inf; }
void bad_numbers() {
    auto s=open(matrix(0,{1,2},F{1,big}),8);
    fail(matvec(s,"w",F{2}),E::output_overflow);
    fail(matvec(s,"w",F{-2}),E::output_overflow);
    fail(matvec(s,"w",F{1},{2,invalid_reduction}),E::nonfinite_accumulator);
    for (float bad:{inf,-inf,nan_value}) {
        auto broken=open(matrix(0,{1,2},F{0,bad}),8);
        fail(matvec(broken,"w",F{bad}),E::nonfinite_input);
        CHECK(!broken.stats().peak);
        fail(matvec(broken,"w",F{1}),E::nonfinite_weight);
        fail(read_row(broken,"w",1),E::nonfinite_weight);
        CHECK(!broken.stats().live);
    }
    CHECK(!s.stats().live && !s.stats().slots);
}

void recovery() {
    auto src=matrix(0,{2,1},F{2,3});
    auto s=open(src,8);
    const F x{1,2};
    {
        const auto held=s.read("w",{0,1});
        CHECK(held);
        auto refused=matvec(s,"w",x);
        fail(refused,E::storage);
        CHECK(refused.error().storage.code==wt::Error::budget_exhausted && s.stats().live==1);
    }
    std::stop_source stop;
    src->stop=&stop;
    fail(matvec(s,"w",x,{},stop.get_token()),E::cancelled);
    src->stop=nullptr;
    fail(read_row(s,"w",0,{},stop.get_token()),E::cancelled);
    src->fault=cc::Error::short_read;
    auto failed=matvec(s,"w",x);
    fail(failed,E::storage);
    CHECK(failed.error().storage.cause==cc::Error::short_read);
    src->fault=cc::Error::ok;
    CHECK(matvec(s,"w",x)==F{8} && !s.stats().live);
}

void environment() {
    auto s=open(matrix(0,{1,1},F{1}),4);
    const unsigned old=_mm_getcsr();
    CHECK(std::fegetround()==FE_TONEAREST && std::fesetround(FE_DOWNWARD)==0);
    fail(matvec(s,"w",F{1}),E::floating_environment);
    CHECK(std::fegetround()==FE_DOWNWARD && std::fesetround(FE_TONEAREST)==0);
    for (unsigned bad:{0x8000U,0x0040U,0x2000U}) {
        _mm_setcsr(old|bad);
        fail(decode(1,bytes(std::uint16_t(0))),E::floating_environment);
        CHECK(_mm_getcsr()==(old|bad));
        _mm_setcsr(old);
    }
    CHECK(matvec(s,"w",F{1})==F{1});
}

void swap() {
    W seed=17439;
    const auto value=[&](){
        seed=1664525U*seed+1013904223U;
        return float(int(seed%2049U)-1024)/1024.F;
    };
    for (U cols:{1U,3U,9U,64U,127U}) {
        F matrix_data(11*cols),x(cols),ref(11);
        for (auto& v:matrix_data) v=value();
        for (auto& v:x) v=value();
        for (U r=0;r<11;++r) {
            long double sum=0;
            for (U c=0;c<cols;++c) sum+=static_cast<long double>(x[c])*matrix_data[r*cols+c];
            ref[r]=float(sum);
        }
        for (U cap:{4U,33U,257U,8192U}) {
            auto s=open(matrix(0,{cols,11},matrix_data),cap);
            Options opts{};
            const auto exec=[&](){return matvec(s,"w",x,opts);};
            for (auto next:{ordered,fused,ordered}) {
                opts.reduce=next;
                CHECK(exec()==ref);
                CHECK(!s.stats().live && !s.stats().slots && s.stats().peak<=cap);
            }
        }
    }
}
void ordered_windows() {
    // Cross both the 1024-element cancellation boundary and a partial last row.
    constexpr U k=2053;
    F data(3*k),x(k,1);
    data[1023]=0x1p54F;
    data[1024]=1;
    data[1025]=-0x1p54F; // A reordered sum could keep the lost 1.
    data[k-1]=small;
    data[k+1024]=-small;
    data[2*k]=big;
    data[2*k+1]=-big;
    data[3*k-1]=1.25F;
    x[0]=x[1]=2;
    const F expected{small,-small,1.25F};
    for (U cap:{257U,4095U,4096U,4101U,8213U,32768U}) {
        auto s=open(matrix(0,{k,3},data),cap);
        for (auto next:{ordered,fused,ordered}) {
            const auto v=matvec(s,"w",x,{k,next});
            CHECK(v && v->size()==expected.size());
            for (U i=0;i<expected.size();++i) CHECK(bits((*v)[i])==bits(expected[i]));
            CHECK(!s.stats().live && !s.stats().slots && s.stats().peak<=cap);
        }
    }
    data[2*k+1]=0;
    data[3*k-1]=std::bit_cast<float>(0x7f800001U);
    fail(matvec(open(matrix(0,{k,3},data),32768),"w",x),E::nonfinite_weight);
    data[k]=big; // Earlier row overflow must win over the later malformed weight.
    fail(matvec(open(matrix(0,{k,3},data),32768),"w",x),E::output_overflow);
}

constexpr V head_name="output.weight";

std::shared_ptr<Source> head_source(U cols,U rows,const F& data) {
    Writer w;
    w.head();
    w.text(head_name);
    w.put(W{2}); w.put(cols); w.put(rows);
    w.put(W{0}); w.put(U{0}); w.align();
    for (float val:data) w.put(val);
    return std::make_shared<Source>(std::move(w.raw));
}

void head_order() {
    constexpr U rows=13;
    std::stop_source stoppable;
    for (U cols:{3U,17U,257U,1027U}) {
        F x(cols,1),data(rows*cols);
        for (U r=0;r<rows;++r) {
            const auto start=r*cols;
            data[start]=0x1p54F;
            data[start+1]=1;
            data[start+2]=-0x1p54F;
            if (cols>3) data[start+cols-1]=(r%2 ? -1.F : 1.F)*(r<2 ? small : float(r)/4.F);
        }
        // Open on both sides of the four-row threshold and split rows at
        // different columns. The stoppable call forces the old scalar path.
        for (U cap:{U{4},4*cols*3-1,4*cols*4,4*cols*4+7,4*cols*rows}) {
            auto s=open(head_source(cols,rows,data),cap);
            const auto fast=matvec(s,head_name,x);
            const auto slow=matvec(s,head_name,x,{},stoppable.get_token());
            const auto alt=matvec(s,head_name,x,{cols>rows ? cols : rows,fused});
            CHECK(fast && slow && alt && fast->size()==rows && slow->size()==rows && alt->size()==rows);
            for (U r=0;r<rows;++r) {
                const float expected=cols>3 ? data[(r+1)*cols-1] : 0.F;
                CHECK(bits((*fast)[r])==bits(expected));
                CHECK(bits((*fast)[r])==bits((*slow)[r]) && bits((*fast)[r])==bits((*alt)[r]));
            }
            CHECK(!s.stats().live && !s.stats().slots && s.stats().peak<=cap);
        }
    }
}

void head_failures() {
    constexpr U cols=5,rows=7,capacity=4*cols*rows;
    const F x{2,1,1,1,1};
    const auto snan=std::bit_cast<float>(0x7f800001U);
    F data(cols*rows,1);
    data[2*cols+1]=snan;
    data[0]=big;
    auto first_overflow=open(head_source(cols,rows,data),capacity);
    fail(matvec(first_overflow,head_name,x),E::output_overflow);
    CHECK(!first_overflow.stats().live && !first_overflow.stats().slots);
    data[0]=snan;
    data[2*cols+1]=1;
    data[2*cols]=big;
    auto first_invalid=open(head_source(cols,rows,data),capacity);
    fail(matvec(first_invalid,head_name,x),E::nonfinite_weight);
    CHECK(!first_invalid.stats().live && !first_invalid.stats().slots);
    data[0]=data[2*cols]=1;
    auto src=head_source(cols,rows,data);
    auto s=open(src,capacity);
    fail(matvec(s,head_name,x,{max_values,invalid_reduction}),E::nonfinite_accumulator);
    std::stop_source stop;
    src->stop=&stop;
    fail(matvec(s,head_name,x,{},stop.get_token()),E::cancelled);
    src->stop=nullptr;
    fail(matvec(s,head_name,x,{},stop.get_token()),E::cancelled);
    CHECK(matvec(s,head_name,x)==F(rows,6));
    CHECK(!s.stats().live && !s.stats().slots && s.stats().peak<=capacity);
}

void run(int group) {
    switch (group) {
    case 1: exhaustive(1); break;
    case 2: exhaustive(30); break;
    case 3: scalars(); break;
    case 4: shapes(); break;
    case 5: mixed(); break;
    case 6: invalid(); break;
    case 7: rounding(); break;
    case 8: bad_numbers(); head_failures(); break;
    case 9: recovery(); break;
    case 10: environment(); break;
    case 11: swap(); ordered_windows(); head_order(); break;
    default: CHECK(false);
    }
}
} // namespace
int main(int argc, char** argv) { return test::run(argc,argv,11,run); }

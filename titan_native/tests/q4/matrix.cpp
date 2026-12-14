#include "../numeric/fixture.hpp"
#include "titan/q4.hpp"

#include <cmath>
#include <limits>

namespace {
using namespace sample;
namespace num=titan::numeric::v1;
using Method=num::q4::Method;
using E=num::Error;
using F=num::Vector;

struct Both {
    Bytes packed;
    F dense;
    explicit Both(U count) {
        constexpr std::uint16_t half[]{0x3c00,0xbc00,0x3800,0x8000,0x0001,0x7bff,0xc200};
        constexpr float scale[]{1,-1,.5F,-0.F,0x1p-24F,65504,-3};
        for (U k=0;k<count;++k) {
            const auto h=half[k%7];
            packed.push_back(B(h&255U));
            packed.push_back(B(h>>8));
            std::array<int,32> values{};
            for (U i=0;i<32;++i) {
                values[i]=int((11*k+i*7+i/16*(k+5))%16);
                dense.push_back(float(values[i]-8)*scale[k%7]);
            }
            for (U i=0;i<16;++i) packed.push_back(B(values[i]+16*values[i+16]));
        }
    }
};

void fail(const num::Result<F>& r,E e) {
    CHECK(!r && r.error().code==e && !num::reason(r.error()).empty());
}
void equal(const num::Result<F>& a,const num::Result<F>& b) {
    CHECK(a && b && a->size()==b->size());
    for (U i=0;i<a->size();++i) CHECK(std::bit_cast<W>((*a)[i])==std::bit_cast<W>((*b)[i]));
}
void clear(const wt::Store& s) {
    CHECK(!s.stats().live && !s.stats().slots && s.stats().peak<=s.capacity());
}

void compare(U rows,U blocks) {
    const U cols=32*blocks;
    const Both sample(rows*blocks);
    auto dense=open(matrix(0,{cols,rows},sample.dense),303);
    auto src=matrix(2,{cols,rows},sample.packed);
    F input(cols);
    for (U i=0;i<cols;++i) input[i]=float(int(i*41%97)-48)/17.F;
    for (U cap:{18U,19U,35U,36U,37U,127U,8192U}) {
        auto q=open(src,cap);
        num::Options opt;
        const auto mul=[&](){ return num::matvec(q,"w",input,opt); };
        for (auto method:{Method::paired,Method::linear,Method::paired}) {
            opt.nibbles=method;
            for (auto reduce:{num::ordered,num::fused}) {
                opt.reduce=reduce;
                equal(mul(),num::matvec(dense,"w",input,opt));
                for (U r=0;r<rows;++r)
                    equal(num::read_row(q,"w",r,opt),num::read_row(dense,"w",r,opt));
                clear(q);
                CHECK(q.stats().peak==std::min<U>(cap/18,rows*blocks)*18);
            }
        }
    }
}
void invalid() {
    auto src=matrix(2,{32,2},Both(2).packed);
    auto s=open(src,18);
    fail(num::matvec(open(src,17),"w",F(32)),E::window_too_small);
    fail(num::read_row(s,"w",2),E::invalid_row);
    fail(num::matvec(s,"w",F(31)),E::invalid_shape);
    fail(num::matvec(s,"w",F(33)),E::invalid_shape);
    fail(num::matvec(s,"w",F(32),{31}),E::dimension_limit);
    fail(num::matvec(s,"w",F(32),{32,nullptr}),E::invalid_limits);
    fail(num::read_row(s,"w",0,{32,num::ordered,{},static_cast<Method>(77)}),E::invalid_limits);
    fail(num::read_row(open(matrix(2,{32},Both(1).packed),18),"w",0),E::unsupported_layout);
    fail(num::matvec(open(matrix(2,{32,1,2},Both(2).packed),18),"w",F(32)),E::invalid_rank);
    fail(num::matvec(open(matrix(9,{32,1},Bytes(36)),36),"w",F(32)),E::unsupported_layout);
    fail(num::matvec(open(matrix(3,{32,1},Bytes(20)),20),"w",F(32)),E::unsupported_layout);
    CHECK(!s.stats().peak);
    CHECK(!wt::Store::attach(matrix(2,{31,1},Bytes(18))));
    CHECK(!wt::Store::attach(matrix(2,{33,1},Bytes(36))));
    CHECK(!wt::Store::attach(matrix(2,{32,1},Bytes(17))));
    CHECK(num::matvec(s,"w",F(32),{32})==F{0,0});
    clear(s);
}

double bad(double,float,float) noexcept { return std::numeric_limits<double>::infinity(); }
void numbers() {
    Both broken(4);
    broken.packed[3*18+1]=B{0x7c};
    auto late=open(matrix(2,{64,2},broken.packed),36);
    const float inf=std::numeric_limits<float>::infinity();
    for (float v:{inf,-inf,std::numeric_limits<float>::quiet_NaN()}) {
        F x(64); x.back()=v;
        fail(num::matvec(late,"w",x),E::nonfinite_input);
    }
    CHECK(!late.stats().peak);
    CHECK(num::read_row(late,"w",0));
    fail(num::read_row(late,"w",1),E::nonfinite_weight);
    fail(num::matvec(late,"w",F(64)),E::nonfinite_weight);
    clear(late);
    auto s=open(matrix(2,{32,1},Both(1).packed),18);
    F input(32);
    input[0]=std::numeric_limits<float>::max();
    fail(num::matvec(s,"w",input),E::output_overflow);
    fail(num::matvec(s,"w",input,{32,bad}),E::nonfinite_accumulator);
    input[0]=1;
    CHECK(num::matvec(s,"w",input)==F{-8});
    clear(s);
}

void recovery() {
    auto src=matrix(2,{64,2},Both(4).packed);
    auto s=open(src,36);
    const F input(64);
    {
        const auto held=s.read("w",{0,1});
        CHECK(held);
        const auto denied=num::matvec(s,"w",input);
        fail(denied,E::storage);
        CHECK(denied.error().storage.code==wt::Error::budget_exhausted && s.stats().live==1);
    }
    clear(s);
    src->fault=cc::Error::short_read;
    const auto refused=num::read_row(s,"w",1);
    fail(refused,E::storage);
    CHECK(refused.error().storage.cause==cc::Error::short_read);
    clear(s);
    src->fault=cc::Error::ok;
    std::stop_source stop;
    src->stop=&stop;
    fail(num::matvec(s,"w",input,{},stop.get_token()),E::cancelled);
    clear(s);
    src->stop=nullptr;
    fail(num::read_row(s,"w",1,{},stop.get_token()),E::cancelled);
    clear(s);
    CHECK(num::matvec(s,"w",input)==F{0,0});
    clear(s);
}
void isolation() {
    const auto four=open(matrix(2,{32,1},Both(1).packed),18);
    Bytes data(34,B{255});
    data[0]=B{0};
    data[1]=B{60};
    const auto eight=open(matrix(8,{32,1},data),34);
    num::Options options{};
    F input(32);
    input[0]=1;
    const auto mul=[&](const wt::Store& s){ return num::matvec(s,"w",input,options); };
    options.nibbles=static_cast<Method>(91);
    CHECK(mul(eight)==F{-1});
    fail(mul(four),E::invalid_limits);
    options.nibbles=Method::linear;
    options.blocks=static_cast<num::q8::Method>(92);
    fail(mul(eight),E::invalid_limits);
    CHECK(mul(four)==F{-8});
    options.blocks=num::q8::Method::arithmetic;
    CHECK(mul(eight)==F{-1});
    CHECK(mul(four)==F{-8});
    clear(four);
    clear(eight);
}
void group(int id) {
    switch(id) {
    case 1: compare(1,1); break;
    case 2: compare(7,3); break;
    case 3: compare(3,49); break;
    case 4: invalid(); break;
    case 5: numbers(); break;
    case 6: isolation(); recovery(); break;
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,6,group); }

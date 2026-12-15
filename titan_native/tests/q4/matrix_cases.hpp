#pragma once

#include "../numeric/fixture.hpp"
#include "titan/q4_1.hpp"

#include <cmath>
#include <limits>

namespace q4test {
using namespace sample;
namespace num=titan::numeric::v1;
using Method=num::q4::Method;
using E=num::Error;
using F=num::Vector;

// Independent test encoder for supported layouts sharing a low-nibble plane.
template<W Format>
struct Pattern {
    static constexpr U columns=32;
    static_assert(Format==2 || Format==3 || Format==6 || Format==7);
    static constexpr W code=Format;
    static constexpr bool affine=code==3 || code==7, five=code==6 || code==7;
    static constexpr unsigned width=18U+(five ? 4U : 0U)+(affine ? 2U : 0U);
    static constexpr int bias=five ? 16 : 8;
    static constexpr float first=affine ? 3.F : -float(bias);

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
                constexpr std::uint16_t offsets[]{0x4200,0x8000,0xbc00,0xc900,0x3c00,0x0001,0x7bff};
                constexpr float mins[]{3,-0.F,-1,-10,1,0x1p-24F,65504};
                if constexpr (affine) {
                    packed.push_back(B(offsets[k%7]&255U));
                    packed.push_back(B(offsets[k%7]>>8));
                }
                std::array<int,32> values{};
                for (U i=0;i<32;++i) {
                    values[i]=int((11*k+i*7+i/16*(k+5))%(five ? 32U : 16U));
                    if constexpr (affine)
                        dense.push_back(float(double(values[i])*scale[k%7]+mins[k%7]));
                    else
                        dense.push_back(float(values[i]-bias)*scale[k%7]);
                }
                if constexpr (five) {
                    for (U byte=0;byte<4;++byte) {
                        unsigned flags=0;
                        for (U bit=0;bit<8;++bit)
                            if (values[8*byte+bit]>=16) flags|=1U<<bit;
                        packed.push_back(B(flags));
                    }
                }
                for (U i=0;i<16;++i) packed.push_back(B(values[i]%16+16*(values[i+16]%16)));
            }
        }
    };

};

template<W Format>
struct Cases {
    using Spec=Pattern<Format>;
    using Both=typename Spec::Both;
    static constexpr W code=Format;
    static constexpr auto width=Spec::width;
    static constexpr auto columns=Spec::columns;
    static constexpr bool affine=Spec::affine;
    static constexpr float first=Spec::first;

    static void fail(const num::Result<F>& r,E e) {
        CHECK(!r && r.error().code==e && !num::reason(r.error()).empty());
    }
    static void equal(const num::Result<F>& a,const num::Result<F>& b) {
        CHECK(a && b && a->size()==b->size());
        for (U i=0;i<a->size();++i) CHECK(std::bit_cast<W>((*a)[i])==std::bit_cast<W>((*b)[i]));
    }
    static void clear(const wt::Store& s) {
        CHECK(!s.stats().live && !s.stats().slots && s.stats().peak<=s.capacity());
    }

    static void compare(U rows,U blocks) {
        const U cols=columns*blocks;
        const Both sample(rows*blocks);
        auto dense=open(matrix(0,{cols,rows},sample.dense),303);
        auto src=matrix(code,{cols,rows},sample.packed);
        F input(cols);
        for (U i=0;i<cols;++i) input[i]=float(int(i*41%97)-48)/17.F;
        for (U cap:{width,width+1,2*width-1,2*width,2*width+1,(width<127 && code!=11 ? 127U : 511U),8192U}) {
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
                    CHECK(q.stats().peak==std::min<U>(cap/width,rows*blocks)*width);
                }
            }
        }
    }
    static void invalid() {
        auto src=matrix(code,{columns,2},Both(2).packed);
        auto s=open(src,width);
        fail(num::matvec(open(src,width-1),"w",F(columns)),E::window_too_small);
        fail(num::read_row(s,"w",2),E::invalid_row);
        fail(num::matvec(s,"w",F(columns-1)),E::invalid_shape);
        fail(num::matvec(s,"w",F(columns+1)),E::invalid_shape);
        fail(num::matvec(s,"w",F(columns),{columns-1}),E::dimension_limit);
        fail(num::matvec(s,"w",F(columns),{columns,nullptr}),E::invalid_limits);
        fail(num::read_row(s,"w",0,{columns,num::ordered,{},static_cast<Method>(77)}),E::invalid_limits);
        fail(num::read_row(open(matrix(code,{columns},Both(1).packed),width),"w",0),E::unsupported_layout);
        fail(num::matvec(open(matrix(code,{columns,1,2},Both(2).packed),width),"w",F(columns)),E::invalid_rank);
        fail(num::matvec(open(matrix(9,{32,1},Bytes(36)),36),"w",F(columns)),E::unsupported_layout);
        fail(num::matvec(open(matrix(20,{32,1},Bytes(18)),18),"w",F(columns)),E::unsupported_layout);
        CHECK(!s.stats().peak);
        CHECK(!wt::Store::attach(matrix(code,{columns-1,1},Bytes(width))));
        CHECK(!wt::Store::attach(matrix(code,{columns+1,1},Bytes(2*width))));
        CHECK(!wt::Store::attach(matrix(code,{columns,1},Bytes(width-1))));
        CHECK(num::matvec(s,"w",F(columns),{columns})==F{0,0});
        clear(s);
    }

    static double bad(double,float,float) noexcept { return std::numeric_limits<double>::infinity(); }
    static void numbers() {
        for (U field=1;field<=(affine ? 3U : 1U);field+=2) {
            Both broken(4);
            constexpr U first_half=code==10 ? width-4U : (code==11 || code==14 ? width-2U : 0U);
            broken.packed[3*width+first_half+field]=B{0x7c};
            auto late=open(matrix(code,{2*columns,2},broken.packed),2*width);
            const float inf=std::numeric_limits<float>::infinity();
            for (float v:{inf,-inf,std::numeric_limits<float>::quiet_NaN()}) {
                F x(2*columns); x.back()=v;
                fail(num::matvec(late,"w",x),E::nonfinite_input);
            }
            CHECK(!late.stats().peak);
            CHECK(num::read_row(late,"w",0));
            fail(num::read_row(late,"w",1),E::nonfinite_weight);
            fail(num::matvec(late,"w",F(2*columns)),E::nonfinite_weight);
            clear(late);
        }
        auto s=open(matrix(code,{columns,1},Both(1).packed),width);
        F input(columns);
        input[0]=std::numeric_limits<float>::max();
        fail(num::matvec(s,"w",input),E::output_overflow);
        fail(num::matvec(s,"w",input,{columns,bad}),E::nonfinite_accumulator);
        input[0]=1;
        CHECK(num::matvec(s,"w",input)==F{first});
        clear(s);
    }

    static void recovery() {
        auto src=matrix(code,{2*columns,2},Both(4).packed);
        auto s=open(src,2*width);
        const F input(2*columns);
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
    static void isolation() {
        const auto nibbles=open(matrix(code,{columns,1},Both(1).packed),width);
        Bytes data(34,B{255});
        data[0]=B{0};
        data[1]=B{60};
        const auto eight=open(matrix(8,{32,1},data),34);
        num::Options options{};
        F input(columns);
        input[0]=1;
        const auto mul=[&](const wt::Store& s){
            const auto n=&s==&eight ? 32U : columns;
            return num::matvec(s,"w",std::span(input).first(n),options);
        };
        options.nibbles=static_cast<Method>(91);
        CHECK(mul(eight)==F{-1});
        fail(mul(nibbles),E::invalid_limits);
        options.nibbles=Method::linear;
        options.blocks=static_cast<num::q8::Method>(92);
        fail(mul(eight),E::invalid_limits);
        CHECK(mul(nibbles)==F{first});
        options.blocks=num::q8::Method::arithmetic;
        CHECK(mul(eight)==F{-1});
        CHECK(mul(nibbles)==F{first});
        clear(nibbles);
        clear(eight);
    }
    static void ordered_k() requires (code>=10 && code<=14) {
        constexpr U cols=4*columns;
        const Both one(1);
        Bytes data;
        for (U i=0;i<8;++i) data.insert(data.end(),one.packed.begin(),one.packed.end());
        F input(cols);
        input[0]=0x1p60F;
        input[columns]=1;
        input[2*columns]=-0x1p60F;
        input[3*columns]=0.5F;
        // The middle unit is rounded away before cancellation. A regrouped
        // reduction could keep it, or lose the final half in a separate lane.
        const F expected(2,first*0.5F);
        for (U cap:{width,3*width+1,8*width}) {
            auto s=open(matrix(code,{cols,2},data),cap);
            num::Options opt{};
            for (auto method:{Method::paired,Method::linear}) {
                opt.nibbles=method;
                for (auto reduce:{num::ordered,num::fused,num::ordered}) {
                    opt.reduce=reduce;
                    CHECK(num::matvec(s,"w",input,opt)==expected);
                    clear(s);
                }
            }
        }
    }

    static void group(int id) {
        switch(id) {
        case 1: compare(1,1); break;
        case 2: compare(7,3); break;
        case 3: compare(3,49); break;
        case 4: invalid(); break;
        case 5:
            numbers();
            if constexpr (code>=10 && code<=14) ordered_k();
            break;
        case 6: isolation(); recovery(); break;
        }
    }
};
} // namespace q4test

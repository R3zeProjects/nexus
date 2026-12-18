#include "titan/q5_k.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <xmmintrin.h>

namespace {
namespace n=titan::numeric::v1;
namespace q=n::q5_k;
using B=std::byte;
using E=n::Error;
using U=std::uint32_t;
using Packet=std::array<B,176>;
constexpr q::Method methods[]{q::Method::paired,q::Method::linear};
static_assert(sizeof(q::Block)==32*sizeof(float) && q::bytes==176 && q::values==256 && q::segments==8);

void fails(const n::Result<q::Block>& r,E e) {
    CHECK(!r && r.error().code==e && !n::reason(r.error()).empty());
}
U bits(float v) { return std::bit_cast<U>(v); }

void half(Packet& packet,U at,U h) {
    packet[at]=B(h&255U);
    packet[at+1]=B(h>>8);
}
double value(U h) {
    const int e=int(h/1024%32);
    const int mant=int(h%1024)+(e ? 1024 : 0);
    const auto x=std::ldexp(double(mant),e ? e-25 : -24);
    return h>=32768 ? -x : x;
}

// Test-side encoder: emit four pairs of S/M codes into their original bit positions.
void pack(Packet& p,U scale,U bias) {
    for (U i=0;i<4;++i) {
        const U sd=(scale+11*i+44)%64, md=(bias+17*i+68)%64;
        p[4+i]=B((scale+11*i)%64+64*(sd/16));
        p[8+i]=B((bias+17*i)%64+64*(md/16));
        p[12+i]=B(sd%16+16*(md%16));
    }
}
void lanes(Packet& p,U seed) {
    for (U i=0;i<32;++i) p[16+i]=B((seed/3+19*i)%256);
    for (U i=0;i<128;++i) p[48+i]=B((seed+i)%256);
}
void verify(const Packet& p,q::Method method,U scale,U bias,U seed,double d,double m) {
    for (U g=0;g<8;++g) {
        const auto decoded=q::decode(p,g,method);
        CHECK(decoded);
        const double s=(scale+g*11)%64, t=(bias+g*17)%64;
        for (U i=0;i<32;++i) {
            U pair=(seed+(g/2)*32+i)%256;
            const U high=((seed/3+19*i)/(1U<<g))%2;
            const U x=16*high+((g%2) ? pair/16 : pair%16);
            CHECK(bits((*decoded)[i])==bits(float(d*s*x-m*t)));
        }
    }
}
void sweep(q::Method method) {
    constexpr U anchors[]{
        0x0000,0x8000,0x0001,0x8001,0x03ff,0x83ff,0x3c00,0xbc00,
        0x7bff,0xfbff,0x0400,0x8400,0x3555,0xb555,0x4900,0xb808
    };
    U finite=0,bad=0;
    for (const bool vary_min:{false,true}) for (U h=0;h<65536;++h) {
        Packet p{};
        half(p,vary_min ? 2U : 0U,h);
        if ((h/1024)%32==31) {
            fails(q::decode(p,h%8,method),E::nonfinite_weight);
            ++bad;
            continue;
        }
        const U k=anchors[h%16];
        half(p,vary_min ? 0U : 2U,k);
        pack(p,h,h/64);
        lanes(p,h);
        verify(p,method,h,h/64,h,value(vary_min?k:h),value(vary_min?h:k));
        ++finite;
    }
    CHECK(finite==126976 && bad==4096);
}

void width() {
    std::array<B,290> raw{};
    for (std::size_t len=0;len<=raw.size();++len) {
        const auto part=std::span(raw).first(len);
        if (len!=176) for (auto method:methods) fails(q::decode(part,0,method),E::invalid_width);
        const auto scalar=n::decode(13,part);
        CHECK(!scalar && scalar.error().code==E::unsupported_layout);
    }
    raw[0]=B{1};
    raw[2]=B{0xbe}; // d=-1.5
    raw[4]=B{0x40}; // dm=2
    raw[5]=B{1};   // S[0]=1
    raw[9]=B{7};   // M[0]=7
    raw[16]=B{0xf5}; // S[7]=5 M[7]=15
    raw[49]=B{15};
    raw[176]=B{0x80};
    const auto before=raw;
    for (auto method:methods) {
        const auto view=std::span(raw).subspan(1,176);
        const auto first=q::decode(view,0,method),last=q::decode(view,7,method);
        CHECK(first && (*first)[0]==-36.5F && (*first)[1]==-14);
        CHECK(last && (*last)[31]==-90 && (*last)[0]==-30);
    }
    CHECK(raw==before);
}
void controls() {
    Packet p{};
    std::stop_source stop;
    stop.request_stop();
    const auto invalid=static_cast<q::Method>(123);
    fails(q::decode({},8,invalid,stop.get_token()),E::cancelled);
    fails(q::decode({},8,invalid),E::invalid_limits);
    for (auto method:methods) {
        fails(q::decode({},8,method),E::invalid_width);
        fails(q::decode(p,8,method),E::invalid_row);
        fails(q::decode(p,~n::Count{0},method),E::invalid_row);
        fails(q::decode(p,7,method,stop.get_token()),E::cancelled);
        CHECK(q::decode(p,7,method));
    }
}
void environment() {
    Packet packet{};
    CHECK(n::environment_ok());
    const auto csr=_mm_getcsr();
    for (auto mask:{0x40U,0x8000U,0x8040U}) {
        _mm_setcsr(csr|mask);
        for (auto method:methods) fails(q::decode(packet,3,method),E::floating_environment);
        CHECK(_mm_getcsr()==(csr|mask));
        _mm_setcsr(csr);
    }
    CHECK(!std::fesetround(FE_DOWNWARD));
    fails(q::decode(packet,0),E::floating_environment);
    CHECK(std::fegetround()==FE_DOWNWARD);
    CHECK(!std::fesetround(FE_TONEAREST));
    CHECK(q::decode(packet,0));
}
void positions(q::Method method) {
    Packet p{};
    half(p,0,0x3c00);
    half(p,2,0x3c00);
    for (U s=0;s<64;++s) for (U m=0;m<64;++m) {
        pack(p,s,m);
        const U seed=(s*64+m)%256;
        lanes(p,seed);
        verify(p,method,s,m,seed,1.,1.);
    }
    p={};
    half(p,0,0x3c00);half(p,2,0x3c00);
    for (U i=48;i<p.size();++i) p[i]=B{0x11};
    for (U bit=0;bit<96;++bit) {
        p[4+bit/8]=B(1U<<(bit%8));
        const U lane=(bit/8)%4;
        const U group=lane+(bit>=64 || bit%8>=6 ? 4U : 0U);
        const bool negative=bit>=64 ? bit%8>=4 : bit>=32;
        const U power=bit>=64 ? bit%4 : bit%8>=6 ? bit%8-2 : bit%8;
        for (U g=0;g<8;++g) {
            auto out=q::decode(p,g,method);
            CHECK(out);
            const float coefficient=float(1U<<power)*(negative?-1.F:1.F);
            for (float x:*out) CHECK(x==(group==g ? coefficient : 0.F));
        }
        p[4+bit/8]=B{};
    }
}
// The high bit is indexed by segment, not by the nibble within its byte.
// A single high bit must affect exactly one out of 256 output positions.
void plane(q::Method method) {
    Packet p{};
    half(p,0,0x3c00);
    for (U i=0;i<4;++i) p[4+i]=p[12+i]=B{1};
    for (U lo:{0U,15U}) {
        for (U i=48;i<p.size();++i) p[i]=B(lo*17U);
        for (U pos=0;pos<256;++pos) {
            p[16+pos%32]=B(1U<<(pos/32));
            for (U g=0;g<8;++g) {
                auto row=q::decode(p,g,method);
                CHECK(row);
                for (U i=0;i<32;++i) CHECK((*row)[i]==float(lo+(32*g+i==pos ? 16U : 0U)));
            }
            p[16+pos%32]=B{};
        }
    }
    for (U x=0;x<32;++x) {
        for (U i=16;i<48;++i) p[i]=x>=16 ? B{0xff} : B{};
        for (U i=48;i<p.size();++i) p[i]=B((x%16)*17U);
        for (U g=0;g<8;++g) {
            auto row=q::decode(p,g,method);
            CHECK(row);
            for (float actual:*row) CHECK(actual==float(x));
        }
    }
}
void edges(q::Method method) {
    Packet p{};
    p[4]=p[8]=B{1};
    half(p,0,1);
    half(p,2,0xbc00);
    p[48]=B{1};
    p[49]=B{3};
    auto x=q::decode(p,0,method);
    CHECK(x && bits((*x)[0])==0x3f800000U && bits((*x)[1])==0x3f800002U);
    half(p,0,0x8000);half(p,2,0);
    x=q::decode(p,0,method);
    CHECK(x && bits((*x)[0])==0x80000000U && bits((*x)[5])==0x80000000U);
    half(p,2,0x8000);
    x=q::decode(p,0,method);
    CHECK(x && bits((*x)[0])==0U);
    half(p,0,0x7bff);half(p,2,0xfbff);
    p[4]=p[8]=B{63};p[48]=B{15};p[16]=B{1};
    x=q::decode(p,0,method);
    CHECK(x && (*x)[0]==65504.F*63.F*32.F);
}
void swap() {
    Packet packet{};
    pack(packet,3,51);
    lanes(packet,115);
    half(packet,0,0x4242);half(packet,2,0xb800);
    const auto first=q::decode(packet,7);
    CHECK(first);
    for (auto method:{methods[0],methods[1],methods[0]}) {
        positions(method);
        plane(method);
        edges(method);
        const auto answer=q::decode(packet,7,method);
        CHECK(answer);
        for (U i=0;i<32;++i) CHECK(bits((*answer)[i])==bits((*first)[i]));
    }
}
void group(int id) {
    switch (id) {
    case 1: sweep(methods[0]); break;
    case 2: sweep(methods[1]); break;
    case 3: width(); break;
    case 4: controls(); break;
    case 5: environment(); break;
    case 6: swap(); break;
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,6,group); }

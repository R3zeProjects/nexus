#include "titan/q2_k.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <xmmintrin.h>

namespace {
namespace n=titan::numeric::v1;
namespace q=n::q2_k;
using B=std::byte;
using E=n::Error;
using U=std::uint32_t;
using Packet=std::array<B,84>;
constexpr q::Method methods[]{q::Method::paired,q::Method::linear};
static_assert(sizeof(q::Block)==32*sizeof(float) && q::bytes==84 && q::values==256 && q::segments==8);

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

// Independent encoder: write a logical column into a 128-weight tile.
void pack(Packet& p,U s,U seed) {
    for (U half_row=0;half_row<16;++half_row)
        p[half_row]=B((s+half_row*77)%256);
    for (U i=0;i<256;++i) {
        const U code=(seed+3*i+i/16+i/32)%4;
        const U tile_start=i-i%128;
        const U shift=2*((i-tile_start)/32);
        p[16+tile_start/4+i%32]|=B(code<<shift);
    }
}
void verify(const Packet& p,q::Method method,U s,U seed,double d,double dm) {
    for (U segment=0;segment<8;++segment) {
        const auto row=q::decode(p,segment,method);CHECK(row);
        for (U j=0;j<32;++j) {
            const U i=segment*32+j;
            const U raw=(s+i/16*77)%256;
            const U symbol=(seed+3*i+i/16+i/32)%4;
            // Products are exact and all terms multiples of 2^-24.
            const double exact=(d*(raw%16))*symbol-dm*(raw/16);
            CHECK(bits((*row)[j])==bits(float(exact)));
        }
    }
}
void sweep(q::Method method) {
    for (U side:{0U,1U}) {
        U finite=0,bad=0;
        for (U h=0;h<65536;++h) {
            Packet p{};
            const U a=side ? 0xb9b1U : h;
            const U b=side ? h : 0x3217U;
            half(p,80,a);half(p,82,b);
            if ((h&31744U)==31744U) {
                fails(q::decode(p,5,method),E::nonfinite_weight);
                ++bad;continue;
            }
            pack(p,h,h/256);
            verify(p,method,h,h/256,value(a),value(b));
            ++finite;
        }
        CHECK(finite==63488 && bad==2048);
    }
}
void width() {
    std::array<B,290> raw{};
    for (std::size_t len=0;len<=raw.size();++len) {
        const auto part=std::span(raw).first(len);
        if (len!=84) for (auto method:methods) fails(q::decode(part,0,method),E::invalid_width);
        const auto scalar=n::decode(10,part);
        CHECK(!scalar && scalar.error().code==E::unsupported_layout);
    }
    raw[0]=B{7}; // unaligned view begins one byte later
    raw[1]=B{0xff};raw[2]=B{0x7f}; // arbitrary fields, not a half
    raw[16]=B{0x72};
    raw[17]=B{3};raw[18]=B{1};raw[80]=B{0x80};
    raw[82]=B{0xbe};raw[84]=B{0x34};
    const auto before=raw;
    for (auto method:methods) {
        const auto view=std::span(raw).subspan(1,84);
        const auto first=q::decode(view,0,method),last=q::decode(view,7,method);
        CHECK(first && (*first)[0]==-71.25F && (*first)[1]==-26.25F && (*first)[2]==-3.75F);
        CHECK(last && (*last)[31]==-7.75F);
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
    for (U s=0;s<256;++s) for (U code=0;code<4;++code) {
        Packet p{};
        half(p,80,0x3c00);half(p,82,0x3800);pack(p,s,code);
        verify(p,method,s,code,1.,.5);
    }
    for (U src=1;src<=2;++src) for (U pos=0;pos<256;++pos) {
        Packet p{};
        half(p,80,0x3c00);
        for (U i=0;i<16;++i) p[i]=B{1};
        p[16+(pos/128)*32+pos%32]=B(src<<(2*(pos/32%4)));
        for (U g=0;g<8;++g) {
            const auto row=q::decode(p,g,method);CHECK(row);
            for (U i=0;i<32;++i) CHECK((*row)[i]==float(pos==32*g+i ? src : 0U));
        }
    }
    for (U bit=0;bit<128;++bit) {
        Packet p{};
        half(p,80,0x3c00);half(p,82,0x3c00);
        for (U i=16;i<80;++i) p[i]=B{0x55};
        p[bit/8]=B(1U<<(bit%8));
        const int factor=(bit%8<4 ? 1 : -1)*int(1U<<(bit%4));
        for (U g=0;g<8;++g) {
            const auto row=q::decode(p,g,method);CHECK(row);
            for (U i=0;i<32;++i) CHECK((*row)[i]==float((32*g+i)/16==bit/8 ? factor : 0));
        }
    }
}
void edges(q::Method method) {
    Packet p{};
    p[0]=B{0xff};p[16]=B{3};
    half(p,80,0x7bff);half(p,82,0xfbff);
    auto x=q::decode(p,0,method);CHECK(x && (*x)[0]==65504.F*60.F);
    half(p,80,0x8000);half(p,82,0);auto y=q::decode(p,0,method);
    CHECK(y && bits((*y)[0])==0x80000000U && bits((*y)[1])==0x80000000U);
    half(p,80,1);half(p,82,2);auto z=q::decode(p,0,method);
    CHECK(z && (*z)[0]==15.F*0x1p-24F && (*z)[1]==-30.F*0x1p-24F);
    half(p,80,0x4000);half(p,82,1);
    p[16]=B{1};p[0]=B{0x11};const auto tie=q::decode(p,0,method);
    CHECK(tie && bits((*tie)[0])==bits(2.F));
    p[0]=B{0x31};const auto adjacent=q::decode(p,0,method);
    CHECK(adjacent && bits((*adjacent)[0])==bits(2.F-0x1p-22F));
}
void swap() {
    Packet packet{};
    pack(packet,3,51);
    half(packet,80,0x4242);half(packet,82,0x3711);
    const auto first=q::decode(packet,7);
    CHECK(first);
    for (auto method:{methods[0],methods[1],methods[0]}) {
        positions(method);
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

#include "titan/q3_k.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <xmmintrin.h>

namespace {
namespace n=titan::numeric::v1;
namespace q=n::q3_k;
using B=std::byte;
using E=n::Error;
using U=std::uint32_t;
using Packet=std::array<B,110>;
constexpr q::Method methods[]{q::Method::paired,q::Method::linear};
static_assert(sizeof(q::Block)==32*sizeof(float) && q::bytes==110 && q::values==256 && q::segments==8);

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

// Encoder by physical groups; code 0..7 represents -4..3.
U scale(U s,U group) { return (s+group*13U)%64; }
U quant(U seed,U index) { return (seed+3U*index+index/16+index/32)%8; }
void set_scale(Packet& p,U group,U raw) {
    p[96+group%8]|=B((raw%16U)<<(4U*(group/8U)));
    p[104+group%4]|=B((raw/16U)<<(2U*(group/4U)));
}
void pack(Packet& p,U s,U seed) {
    for (U g=0;g<16;++g) set_scale(p,g,scale(s,g));
    for (U j=0;j<32;++j) {
        U signs=0;
        for (U part=0;part<2;++part) {
            U low=0;
            for (U k=0;k<4;++k) {
                const U group=4*part+k;
                const U code=quant(seed,32*group+j);
                signs|=(code/4U)<<group;
                low|=(code%4U)<<(2*k);
            }
            p[32+32*part+j]=B(low);
        }
        p[j]=B(signs);
    }
}
void verify(const Packet& p,q::Method method,U s,U code,double d) {
    for (U g=0;g<8;++g) {
        const auto decoded=q::decode(p,g,method);
        CHECK(decoded);
        for (U i=0;i<32;++i) {
            const U pos=g*32+i;
            const int factor=int(scale(s,pos/16))-32;
            const int x=int(quant(code,pos))-4;
            CHECK(bits((*decoded)[i])==bits(float(d*factor*x)));
        }
    }
}
void sweep(q::Method method) {
    U finite=0,bad=0;
    for (U h=0;h<65536;++h) {
        Packet p{};
        half(p,108,h);
        if ((h/1024)%32==31) {
            fails(q::decode(p,h%8,method),E::nonfinite_weight);
            ++bad;
            continue;
        }
        pack(p,h,h/256);
        verify(p,method,h,h/256,value(h));
        ++finite;
    }
    CHECK(finite==63488 && bad==2048);
}

void width() {
    std::array<B,290> raw{};
    for (std::size_t len=0;len<=raw.size();++len) {
        const auto part=std::span(raw).first(len);
        if (len!=110) for (auto method:methods) fails(q::decode(part,0,method),E::invalid_width);
        const auto scalar=n::decode(11,part);
        CHECK(!scalar && scalar.error().code==E::unsupported_layout);
    }
    raw[0]=B{7}; // unaligned view begins one byte later
    raw[1]=B{0xff};raw[2]=B{0x7f}; // arbitrary mask bits, not a half
    raw[33]=B{3};raw[34]=B{1};
    raw[96]=B{0xc0};
    raw[104]=B{0xf0};raw[108]=B{0xc0}; // last scale: 63 - 32 = 31
    raw[110]=B{0xbe}; // d=-1.5
    const auto before=raw;
    for (auto method:methods) {
        const auto view=std::span(raw).subspan(1,110);
        const auto first=q::decode(view,0,method),last=q::decode(view,7,method);
        CHECK(first && (*first)[0]==144 && (*first)[1]==48 && (*first)[2]==-192);
        CHECK(last && (*last)[31]==46.5F);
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
    for (U s=0;s<64;++s) for (U code=0;code<8;++code) {
        Packet p{};
        half(p,108,0x3c00);pack(p,s,code);
        verify(p,method,s,code,1.);
    }
    // A single one in the mask changes only one code from -4 to 0.
    // A single low bit changes the same code to -3 or -2.
    for (U source=0;source<3;++source) for (U pos=0;pos<256;++pos) {
        Packet p{};
        half(p,108,0x3c00);
        for (U i=0;i<16;++i) set_scale(p,i,33);
        if (!source) p[pos%32]=B(1U<<(pos/32));
        else p[32+(pos/128)*32+pos%32]=B(source<<(2*(pos/32%4)));
        for (U g=0;g<8;++g) {
            const auto row=q::decode(p,g,method);CHECK(row);
            for (U i=0;i<32;++i) {
                const auto add=pos==32*g+i ? int(source ? source : 4U) : 0;
                CHECK((*row)[i]==float(-4+add));
            }
        }
    }
    for (U bit=0;bit<96;++bit) {
        Packet p{};
        half(p,108,0x3c00);
        p[96+bit/8]=B(1U<<(bit%8));
        const U group=bit<64 ? bit/8+8*(bit%8/4) : (bit-64)/8+4*(bit%8/2);
        const U power=bit<64 ? bit%4 : 4+bit%2;
        for (U g=0;g<8;++g) {
            const auto row=q::decode(p,g,method);CHECK(row);
            for (U i=0;i<32;++i) {
                const int change=(2*g+i/16==group) ? int(1U<<power) : 0;
                CHECK((*row)[i]==float(128-4*change));
            }
        }
    }
}
void edges(q::Method method) {
    Packet p{};
    half(p,108,0x7bff);
    auto x=q::decode(p,0,method);CHECK(x && (*x)[0]==65504.F*128.F);
    half(p,108,0x8000);
    p[0]=B{1}; // q==0 with a negative integer scale
    auto y=q::decode(p,0,method);
    CHECK(y && bits((*y)[0])==0 && bits((*y)[1])==0x80000000U);
    half(p,108,1);
    auto z=q::decode(p,0,method);
    CHECK(z && bits((*z)[0])==0x80000000U && (*z)[1]==0x1p-17F);
}
void swap() {
    Packet packet{};
    pack(packet,3,51);
    half(packet,108,0x4242);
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

#include "titan/q6_k.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <xmmintrin.h>

namespace {
namespace n=titan::numeric::v1;
namespace q=n::q6_k;
using B=std::byte;
using E=n::Error;
using U=std::uint32_t;
using Packet=std::array<B,210>;
constexpr q::Method methods[]{q::Method::paired,q::Method::linear};
static_assert(sizeof(q::Block)==32*sizeof(float) && q::bytes==210 && q::values==256 && q::segments==8);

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

// Test encoder starts from logical positions, rather than decoder byte cursors.
void encode(Packet& p,U i,U code) {
    const U pair=i/128*64+i%64, slot=i/128*32+i%32;
    const U a=(i/64%2)*4, b=(i/32%4)*2;
    p[pair]|=B((code%16)<<a);
    p[128+slot]|=B((code/16)<<b);
}
U scale(U seed,U group) { return (seed+37*group)%256; }
U quant(U seed,U index) { return (seed+13*index+index/8)%64; }

void pack(Packet& p,U s,U code) {
    for (U i=0;i<256;++i) encode(p,i,quant(code,i));
    for (U i=0;i<16;++i) p[192+i]=B(scale(s,i));
}
void verify(const Packet& p,q::Method method,U s,U code,double d) {
    for (U g=0;g<8;++g) {
        const auto decoded=q::decode(p,g,method);
        CHECK(decoded);
        for (U i=0;i<32;++i) {
            const U pos=g*32+i;
            const int factor=int((scale(s,pos/16)+128)%256)-128;
            const int x=int(quant(code,pos))-32;
            CHECK(bits((*decoded)[i])==bits(float(d*factor*x)));
        }
    }
}
void sweep(q::Method method) {
    U finite=0,bad=0;
    for (U h=0;h<65536;++h) {
        Packet p{};
        half(p,208,h);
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
        if (len!=210) for (auto method:methods) fails(q::decode(part,0,method),E::invalid_width);
        const auto scalar=n::decode(14,part);
        CHECK(!scalar && scalar.error().code==E::unsupported_layout);
    }
    raw[0]=B{7}; // unaligned view begins one byte later
    raw[1]=B{0xff};
    raw[2]=B{0x7f}; // legal data even if interpreted as a nonfinite half
    raw[129]=B{0x03};
    raw[193]=B{0x80};
    raw[208]=B{0x7f};
    raw[210]=B{0xbe}; // d=-1.5
    const auto before=raw;
    for (auto method:methods) {
        const auto view=std::span(raw).subspan(1,210);
        const auto first=q::decode(view,0,method),last=q::decode(view,7,method);
        CHECK(first && (*first)[0]==192.F*31.F && (*first)[1]==-192.F*17.F);
        CHECK(last && (*last)[31]==-1.5F*127.F*(-32.F));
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
    for (U s=0;s<256;++s) for (U code=0;code<64;++code) {
        Packet p{};
        half(p,208,0x3c00);
        pack(p,s,code);
        verify(p,method,s,code,1.);
    }
    for (U bit=0;bit<1536;++bit) {
        Packet p{};
        half(p,208,0x3c00);
        for (U i=192;i<208;++i) p[i]=B{1};
        p[bit/8]=B(1U<<(bit%8));
        const U slot=(bit/8)%32;
        const U g=bit<1024 ? (bit/512)*4+(bit/256)%2+2*(bit/4%2)
                           : (bit-1024)/256*4+(bit/2)%4;
        const U power=bit<1024 ? bit%4 : (4+bit%2);
        for (U t=0;t<8;++t) {
            const auto out=q::decode(p,t,method);
            CHECK(out);
            for (U i=0;i<32;++i)
                CHECK((*out)[i]==-32.F+((i==slot && g==t) ? float(1U<<power) : 0.F));
        }
    }
}
void edges(q::Method method) {
    Packet p{};
    p[192]=B{128};
    encode(p,1,63);
    encode(p,2,32);
    half(p,208,0x7bff);
    auto x=q::decode(p,0,method);
    CHECK(x && (*x)[0]==65504.F*4096 && (*x)[1]==-65504.F*128.F*31.F);
    CHECK(bits((*x)[2])==0x80000000U && bits((*x)[16])==0x80000000U);
    half(p,208,0x8000);
    x=q::decode(p,0,method);
    CHECK(x && bits((*x)[0])==0x80000000U && bits((*x)[1])==0U);
    half(p,208,1);
    x=q::decode(p,0,method);
    CHECK(x && (*x)[0]==std::ldexp(1.F,-12));
}
void swap() {
    Packet packet{};
    pack(packet,3,51);
    half(packet,208,0x4242);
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

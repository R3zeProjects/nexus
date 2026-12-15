#include "titan/q5_1.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <xmmintrin.h>

namespace {
namespace n=titan::numeric::v1;
namespace q=n::q5_1;
using B=std::byte;
using E=n::Error;
using U=std::uint32_t;
using Packet=std::array<B,24>;
constexpr q::Method methods[]{q::Method::paired,q::Method::linear};
static_assert(sizeof(q::Block)==32*sizeof(float) && q::bytes==24 && q::values==32);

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

void sweep(q::Method method) {
    constexpr U anchors[]{
        0x0000,0x8000,0x0001,0x8001,0x03ff,0x83ff,0x3c00,0xbc00,
        0x7bff,0xfbff,0x0400,0x8400,0x3555,0xb555,0x4900,0xb808
    };
    U finite=0,bad=0;
    for (const bool vary_min:{false,true}) for (U h=0;h<65536;++h) {
        Packet bytes{};
        half(bytes,vary_min ? 2U : 0U,h);
        if ((h/1024)%32==31) {
            fails(q::decode(bytes,method),E::nonfinite_weight);
            ++bad;
            continue;
        }
        for (U k=0;k<16;++k) {
            half(bytes,vary_min ? 0U : 2U,anchors[k]);
            const double d=value(vary_min ? anchors[k] : h);
            const double m=value(vary_min ? h : anchors[k]);
            bytes[4]=bytes[5]=k%2==0 ? B{0xff} : B{0};
            bytes[6]=bytes[7]=B{0x55};
            for (U i=0;i<16;++i) bytes[i+8]=B(k*16+i);
            const auto block=q::decode(bytes,method);
            CHECK(block);
            for (U i=0;i<32;++i) {
                const bool top=i<16 ? k%2==0 : i%2==0;
                const U code=(i<16 ? i : k)+(top ? 16U : 0U);
                CHECK(bits((*block)[i])==bits(float(d*code+m)));
                ++finite;
            }
        }
    }
    CHECK(finite==65011712 && bad==4096);
}

void width() {
    std::array<B,72> raw{};
    for (std::size_t len=0;len<=raw.size();++len) {
        const auto part=std::span(raw).first(len);
        if (len!=24) for (auto method:methods) fails(q::decode(part,method),E::invalid_width);
        const auto scalar=n::decode(7,part);
        CHECK(!scalar && scalar.error().code==E::unsupported_layout);
    }
    raw[0]=B{1}; // not part of the input
    raw[2]=B{0xbe}; // d=-1.5
    raw[4]=B{0x40}; // m=2
    raw[5]=B{1};      // high bit of position 0
    raw[8]=B{0x80};   // high bit of position 31
    raw[9]=B{0xf0};
    raw[10]=B{0x18};
    raw[24]=B{0xf0};
    const auto before=raw;
    for (auto method:methods) {
        const auto got=q::decode(std::span(raw).subspan(1,24),method);
        CHECK(got && (*got)[0]==-22 && (*got)[1]==-10 && (*got)[16]==-20.5F && (*got)[17]==.5F);
        CHECK((*got)[15]==2 && (*got)[31]==-44.5F);
    }
    CHECK(raw==before);
}
void controls() {
    Packet packet{};
    std::stop_source stop;
    stop.request_stop();
    const auto invalid=static_cast<q::Method>(123);
    fails(q::decode({},invalid,stop.get_token()),E::cancelled);
    fails(q::decode(packet,invalid),E::invalid_limits);
    for (auto method:methods) {
        fails(q::decode(packet,method,stop.get_token()),E::cancelled);
        CHECK(q::decode(packet,method));
    }
}
void environment() {
    Packet packet{};
    CHECK(n::environment_ok());
    const auto csr=_mm_getcsr();
    for (auto mask:{0x40U,0x8000U,0x8040U}) {
        _mm_setcsr(csr|mask);
        for (auto method:methods) fails(q::decode(packet,method),E::floating_environment);
        CHECK(_mm_getcsr()==(csr|mask));
        _mm_setcsr(csr);
    }
    CHECK(!std::fesetround(FE_DOWNWARD));
    fails(q::decode(packet),E::floating_environment);
    CHECK(std::fegetround()==FE_DOWNWARD);
    CHECK(!std::fesetround(FE_TONEAREST));
    CHECK(q::decode(packet));
}
void positions() {
    for (auto method:methods) {
        for (int sign:{1,-1}) {
            Packet p{};
            half(p,0,sign==1 ? 0x3c00U : 0xbc00U);
            half(p,2,0x4200); // m=3
            for (U lane=0;lane<16;++lane) {
                for (U pair=0;pair<1024;++pair) {
                    p[8+lane]=B(pair%256);
                    p[4+lane/8]=B((pair/256%2)<<(lane%8));
                    p[6+lane/8]=B((pair/512)<<(lane%8));
                    auto got=q::decode(p,method);
                    CHECK(got);
                    const U left=pair%16+16*(pair/256%2);
                    const U right=pair/16%16+16*(pair/512);
                    for (U j=0;j<32;++j) {
                        const U x=j==lane ? left : j==lane+16 ? right : 0;
                        CHECK(bits((*got)[j])==bits(float(sign)*float(x)+3.F));
                    }
                }
                p[8+lane]=B{0};
                p[4+lane/8]=p[6+lane/8]=B{0};
            }
        }
    }
}
void edges(q::Method method) {
    Packet packet{};
    half(packet,0,1); // 2^-24
    half(packet,2,0x3c00); // +1
    packet[8]=B{0x31};
    auto x=q::decode(packet,method);
    CHECK(x && bits((*x)[0])==0x3f800000U && bits((*x)[16])==0x3f800002U);
    half(packet,0,0x8000);
    half(packet,2,0x8000);
    x=q::decode(packet,method);
    CHECK(x && bits((*x)[16])==0x80000000U && bits((*x)[5])==0x80000000U);
    half(packet,0,0);
    x=q::decode(packet,method);
    CHECK(x && bits((*x)[16])==0);
    half(packet,0,0x7bff);
    half(packet,2,0x7bff);
    packet[4]=B{1};
    packet[8]=B{255};
    x=q::decode(packet,method);
    CHECK(x && (*x)[0]==65504.F*32.F);
    half(packet,0,0x3c00);
    half(packet,2,0xbc00);
    packet[8]=B{0x11};
    x=q::decode(packet,method);
    CHECK(x && bits((*x)[16])==0U);
}
void swap() {
    edges(methods[0]);
    edges(methods[1]);
    positions();
    Packet packet{};
    for (U i=0;i<packet.size();++i) packet[i]=B((71U*i+7U)&255U);
    const auto first=q::decode(packet);
    CHECK(first);
    for (int trial=0;trial<3;++trial) {
        const auto answer=q::decode(packet,methods[trial%2]);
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

#include "titan/q8.hpp"
#include "../assertions.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <xmmintrin.h>

namespace {
namespace n=titan::numeric::v1;
namespace q=n::q8;
using B=std::byte;
using E=n::Error;
using U=std::uint32_t;
using Packet=std::array<B,34>;
constexpr q::Method methods[]{q::Method::signed_bits,q::Method::arithmetic};
static_assert(sizeof(q::Block)==32*sizeof(float) && q::bytes==34 && q::values==32);

void fails(const n::Result<q::Block>& r,E e) {
    CHECK(!r && r.error().code==e && !n::reason(r.error()).empty());
}
U bits(float v) { return std::bit_cast<U>(v); }

void sweep(q::Method method) {
    Packet bytes{};
    U finite=0, bad=0;
    for (U h=0;h<65536;++h) {
        bytes[0]=B(h&255U);
        bytes[1]=B(h>>8);
        const int exp=int(h/1024%32);
        if (exp==31) {
            fails(q::decode(bytes,method),E::nonfinite_weight);
            ++bad;
            continue;
        }
        const int mant=int(h%1024)+(exp ? 1024 : 0);
        const double scale=std::ldexp(double(mant),exp==0 ? -24 : exp-25);
        for (U k=0;k<256;k+=32) {
            for (U i=0;i<32;++i) bytes[i+2]=B(k+i);
            const auto block=q::decode(bytes,method);
            CHECK(block);
            for (U i=0;i<32;++i) {
                const int x=int(k+i)-(k+i>=128 ? 256 : 0);
                const double product=(h>=32768 ? -scale : scale)*x;
                CHECK(bits((*block)[i])==bits(float(product)));
                ++finite;
            }
        }
    }
    CHECK(finite==16252928 && bad==2048);
}

void width() {
    std::array<B,72> raw{};
    for (std::size_t len=0;len<=raw.size();++len) {
        const auto part=std::span(raw).first(len);
        if (len!=34) for (auto m:methods) fails(q::decode(part,m),E::invalid_width);
        const auto scalar=n::decode(8,part);
        CHECK(!scalar && scalar.error().code==E::unsupported_layout);
    }
    raw[0]=B{1};
    raw[1]=B{0};
    raw[2]=B{0xbe}; // -1.5
    raw[3]=B{128};
    raw[4]=B{127};
    raw[5]=B{255};
    const auto data=std::span(raw).subspan(1,34);
    const auto before=raw;
    const auto got=q::decode(data);
    CHECK(got && (*got)[0]==192 && (*got)[1]==-190.5F && (*got)[2]==1.5F);
    CHECK(bits((*got)[3])==0x80000000U);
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
void swap() {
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

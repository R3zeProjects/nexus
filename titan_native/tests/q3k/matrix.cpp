#include "../q4/matrix_cases.hpp"

namespace q4test {
// A test encoder independent of both decoding strategies.
template<>
struct Pattern<11> {
    static constexpr U columns=256;
    static constexpr unsigned width=110;
    static constexpr bool affine=false;
    static constexpr float first=128.F;

    struct Both {
        Bytes packed;
        F dense;
        explicit Both(U count) {
            constexpr std::uint16_t half[]{0x3c00,0xbc00,0x3800,0x8000,0x0001,0x7bff,0xc200};
            constexpr float scale[]{1,-1,.5F,-0.F,0x1p-24F,65504,-3};
            for (U k=0;k<count;++k) {
                std::array<U,16> s{};
                std::array<U,256> x{};
                for (U i=0;i<s.size();++i) s[i]=(k*17+i*11)%64;
                for (U i=0;i<x.size();++i) {
                    x[i]=(k*7+13*i+i/16)%8;
                    const int sc=int(s[i/16])-32;
                    dense.push_back(float(double(scale[k%7])*sc*(int(x[i])-4)));
                }
                for (U i=0;i<32;++i) {
                    U mask=0;
                    for (U g=0;g<8;++g) mask|=(x[i+32*g]/4U)<<g;
                    packed.push_back(B(mask));
                }
                for (U start=0;start<256;start+=128)
                    for (U i=0;i<32;++i) {
                        U pairs=0;
                        for (U g=0;g<4;++g) pairs|=(x[start+i+32*g]%4U)<<(2*g);
                        packed.push_back(B(pairs));
                    }
                for (U i=0;i<8;++i) packed.push_back(B(s[i]%16+16*(s[i+8]%16)));
                for (U i=0;i<4;++i) {
                    U upper=0;
                    for (U g=0;g<4;++g) upper|=(s[i+4*g]/16)<<(2*g);
                    packed.push_back(B(upper));
                }
                packed.push_back(B(half[k%7]&255U));
                packed.push_back(B(half[k%7]>>8));
            }
        }
    };
};
} // namespace q4test

int main(int argc,char** argv) {
    return test::run(argc,argv,6,q4test::Cases<11>::group);
}

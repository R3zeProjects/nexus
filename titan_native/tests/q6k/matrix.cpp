#include "../q4/matrix_cases.hpp"

namespace q4test {
// A test encoder independent of both decoding strategies.
template<>
struct Pattern<14> {
    static constexpr U columns=256;
    static constexpr unsigned width=210;
    static constexpr bool affine=false;
    static constexpr float first=4096.F;

    struct Both {
        Bytes packed;
        F dense;
        explicit Both(U count) {
            constexpr std::uint16_t half[]{0x3c00,0xbc00,0x3800,0x8000,0x0001,0x7bff,0xc200};
            constexpr float scale[]{1,-1,.5F,-0.F,0x1p-24F,65504,-3};
            for (U k=0;k<count;++k) {
                std::array<U,16> s{};
                std::array<U,256> x{};
                for (U i=0;i<s.size();++i) s[i]=(128+k*17+i*11)%256;
                for (U i=0;i<x.size();++i) {
                    x[i]=(k*7+13*i+i/16)%64;
                    const int sc=int((s[i/16]+128)%256)-128;
                    dense.push_back(float(double(scale[k%7])*sc*(int(x[i])-32)));
                }
                for (U start=0;start<256;start+=128)
                    for (U i=0;i<64;++i)
                        packed.push_back(B(x[start+i]%16+16*(x[start+i+64]%16)));
                for (U start=0;start<256;start+=128)
                    for (U i=0;i<32;++i) {
                        U hi=0;
                        for (U plane=0;plane<4;++plane)
                            hi|=(x[start+i+plane*32]/16)<<(2*plane);
                        packed.push_back(B(hi));
                    }
                for (U coeff:s) packed.push_back(B(coeff));
                packed.push_back(B(half[k%7]&255U));
                packed.push_back(B(half[k%7]>>8));
            }
        }
    };
};
} // namespace q4test

int main(int argc,char** argv) {
    return test::run(argc,argv,6,q4test::Cases<14>::group);
}

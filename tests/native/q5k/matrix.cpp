#include "../q4/matrix_cases.hpp"

namespace q4test {
// A test encoder independent of both decoding strategies.
template<>
struct Pattern<13> {
    static constexpr U columns=256;
    static constexpr unsigned width=176;
    static constexpr bool affine=true;
    static constexpr float first=-3.F;

    struct Both {
        Bytes packed;
        F dense;
        explicit Both(U count) {
            constexpr std::uint16_t half[]{0x3c00,0xbc00,0x3800,0x8000,0x0001,0x7bff,0xc200};
            constexpr float scale[]{1,-1,.5F,-0.F,0x1p-24F,65504,-3};
            constexpr std::uint16_t offsets[]{0x4200,0x8000,0xbc00,0xc900,0x3c00,0x0001,0x7bff};
            constexpr float mins[]{3,-0.F,-1,-10,1,0x1p-24F,65504};
            for (U k=0;k<count;++k) {
                const auto h=half[k%7],m=offsets[k%7];
                packed.push_back(B(h&255U));
                packed.push_back(B(h>>8));
                packed.push_back(B(m&255U));
                packed.push_back(B(m>>8));
                std::array<U,8> s{},t{};
                for (U g=0;g<8;++g) {
                    s[g]=(k*29+17*g+13)%64;
                    t[g]=(k*37+11*g+1)%64;
                }
                for (U i=0;i<4;++i) packed.push_back(B(s[i]+64*(s[i+4]/16)));
                for (U i=0;i<4;++i) packed.push_back(B(t[i]+64*(t[i+4]/16)));
                for (U i=4;i<8;++i) packed.push_back(B(s[i]%16+16*(t[i]%16)));
                std::array<U,256> x{};
                for (U i=0;i<256;++i) {
                    x[i]=(k*3+i*7+i/32*11)%32;
                    const auto g=i/32;
                    dense.push_back(float(double(s[g]*x[i])*scale[k%7]-double(t[g])*mins[k%7]));
                }
                // The upper plane is transposed: all eight groups share one byte per lane.
                for (U i=0;i<32;++i) {
                    U flags=0;
                    for (U g=0;g<8;++g) flags|=(x[i+32*g]/16)<<g;
                    packed.push_back(B(flags));
                }
                for (U start=0;start<256;start+=64)
                    for (U i=0;i<32;++i) packed.push_back(B(x[start+i]%16+16*(x[start+i+32]%16)));
            }
        }
    };
};
} // namespace q4test

int main(int argc,char** argv) {
    return test::run(argc,argv,6,q4test::Cases<13>::group);
}

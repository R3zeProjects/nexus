#include "../q4/matrix_cases.hpp"

namespace q4test {
// Generate the reference row from logical columns before packing any bytes.
template<>
struct Pattern<10> {
    static constexpr U columns=256;
    static constexpr unsigned width=84;
    static constexpr bool affine=true;
    static constexpr float first=2.5F;

    struct Both {
        Bytes packed;
        F dense;
        explicit Both(U count) {
            constexpr std::uint16_t half[]{0x3c00,0xbc00,0x3800,0x8000,0x0001,0x7bff,0xc200};
            constexpr double scale[]{1,-1,.5,-0.,0x1p-24,65504,-3};
            for (U k=0;k<count;++k) {
                const auto d=k%7,dm=(k+2)%7;
                std::array<U,16> s{};
                std::array<U,256> x{};
                for (U i=0;i<s.size();++i) {
                    s[i]=(17+23*k+47*i)%256;
                    packed.push_back(B(s[i]));
                }
                for (U i=0;i<x.size();++i) {
                    x[i]=(3+7*k+13*i+i/16)%4;
                    const auto fields=s[i/16];
                    dense.push_back(float(scale[d]*double(fields%16)*double(x[i])-scale[dm]*double(fields/16)));
                }
                for (U start=0;start<256;start+=128)
                    for (U i=0;i<32;++i) {
                        U pairs=0;
                        for (U g=0;g<4;++g) pairs|=x[start+i+32*g]<<(2*g);
                        packed.push_back(B(pairs));
                    }
                for (const auto idx:{d,dm}) {
                    packed.push_back(B(half[idx]&255U));
                    packed.push_back(B(half[idx]>>8));
                }
            }
        }
    };
};
} // namespace q4test

int main(int argc,char** argv) {
    return test::run(argc,argv,6,q4test::Cases<10>::group);
}

#include "titan/numeric.hpp"
#include "packed_layout.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <emmintrin.h>
#include <limits>
#include <new>
#include <optional>
#include <xmmintrin.h>

namespace titan::numeric::v1 {
namespace {
using E=Error;
using Bytes=std::span<const std::byte>;
static_assert(sizeof(float)==4 && sizeof(double)==8 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<double>::is_iec559);
static_assert(std::endian::native==std::endian::little); // S0: native x86-64.
static_assert(4*max_values*max_values<=std::numeric_limits<Count>::max());

auto reject(E e) noexcept { return std::unexpected(Failure{e}); }
} // namespace
bool environment_ok() noexcept {
    // Ignore accumulated exception flags; require default masks and no FTZ or DAZ.
    return std::fegetround()==FE_TONEAREST && (_mm_getcsr()&0xffc0U)==0x1f80U;
}
namespace {
constexpr Count width(Word code) noexcept {
    return code==0 ? 4U : (code==1 || code==30 ? 2U : 0U);
}
bool finite_bits(Word bits) noexcept { return (bits&0x7f800000U)!=0x7f800000U; }

/// Input is a complete element with a previously checked code.
Result<float> scalar(Word code,const std::byte* src) noexcept {
    auto byte=[&](int n){ return std::to_integer<Word>(src[n]); };
    Word bits=byte(0)|(byte(1)<<8);
    if (code==0) {
        bits|=(byte(2)<<16)|(byte(3)<<24);
    } else if (code==30) {
        bits<<=16;
    } else {
        const Word sign=(bits&0x8000U)<<16;
        const Word exponent=(bits>>10)&31U;
        Word fraction=bits&1023U;
        if (exponent==31U) return reject(E::nonfinite_weight);
        Word biased=exponent+112U;
        if (exponent==0) {
            if (!fraction) return std::bit_cast<float>(sign);
            biased=113U;
            while ((fraction&1024U)==0) {
                fraction<<=1;
                --biased;
            }
            fraction&=1023U;
        }
        bits=sign|(biased<<23)|(fraction<<13);
    }
    if (!finite_bits(bits)) return reject(E::nonfinite_weight);
    return std::bit_cast<float>(bits);
}

struct Request final {
    View name;
    bool multiply;
    Count row;
    std::span<const float> input;
};
struct Plan final {
    Word code;
    Count size,chunk,cols,rows;
    bool ordered_f32,ordered_k,ordered_q4,ordered_q8,ordered_q4k,ordered_q5k,ordered_q6k;
};

Result<Plan> plan_for(const wt::Store& store,const Request& req,Options opts) noexcept {
    if (!environment_ok()) return reject(E::floating_environment);
    if (!opts.reduce || !opts.limit || opts.limit>max_values) return reject(E::invalid_limits);
    const auto* catalog=store.catalog();
    if (!catalog) return reject(E::store_closed);
    const auto* tensor=catalog->tensor(req.name);
    if (!tensor) return reject(E::unknown_tensor);
    if (tensor->rank!=2 && (req.multiply || tensor->rank!=1)) return reject(E::invalid_rank);
    const Count k=tensor->extent[0];
    const Count m=tensor->rank==2 ? tensor->extent[1] : 1;
    if (req.row>=m) return reject(E::invalid_row);
    const auto* quant=packed::find(tensor->code);
    if (quant && tensor->rank!=2) return reject(E::unsupported_layout);
    if (quant && !quant->valid(opts)) return reject(E::invalid_limits);
    const Count size=quant ? quant->bytes : width(tensor->code);
    if (!size) return reject(E::unsupported_layout);
    const Count chunk=store.capacity()/size;
    if (!chunk) return reject(E::window_too_small);
    if (!k || !m || k>opts.limit || m>opts.limit) return reject(E::dimension_limit);
    const Count per_unit=quant ? quant->columns() : 1U;
    // Check axis bounds before products. Keep logical columns separate from storage units.
    if ((req.multiply && k!=req.input.size()) || k%per_unit || (k/per_unit)*m*size!=tensor->bytes)
        return reject(E::invalid_shape);
    for (float val:req.input) {
        if (!finite_bits(std::bit_cast<Word>(val))) return reject(E::nonfinite_input);
    }
    const Word code=tensor->code;
    const bool ord=req.multiply && opts.reduce==ordered;
    return Plan{code,size,chunk,k,m,
                ord && code==0,ord && (code==10 || code==11),
                ord && code==2,ord && code==8,
                ord && code==12,ord && code==13,ord && code==14};
}

inline std::optional<float> decode_fp16(const std::byte* src) noexcept {
    Word bits=std::to_integer<Word>(src[0])|(std::to_integer<Word>(src[1])<<8);
    const Word sign=(bits&0x8000U)<<16;
    const Word exponent=(bits>>10)&31U;
    Word fraction=bits&1023U;
    if (exponent==31U) return {};
    Word biased=exponent+112U;
    if (exponent==0) {
        if (!fraction) return std::bit_cast<float>(sign);
        biased=113U;
        while ((fraction&1024U)==0) {
            fraction<<=1;
            --biased;
        }
        fraction&=1023U;
    }
    return std::bit_cast<float>(sign|(biased<<23)|(fraction<<13));
}

inline bool q4_four_block(const std::byte* b0,const std::byte* b1,const std::byte* b2,const std::byte* b3,
                          const double* xd,__m128d& acc01,__m128d& acc23) noexcept {
    const auto s0=decode_fp16(b0),s1=decode_fp16(b1),s2=decode_fp16(b2),s3=decode_fp16(b3);
    if (!s0 || !s1 || !s2 || !s3) return false;
    const __m128 scales=_mm_set_ps(*s3,*s2,*s1,*s0);
    const __m128i zero=_mm_setzero_si128();
    const __m128i mask0f=_mm_set1_epi8(0x0f);
    const __m128i eight=_mm_set1_epi32(8);

    const auto* p0=b0+2;
    const auto* p1=b1+2;
    const auto* p2=b2+2;
    const auto* p3=b3+2;

    auto accum=[&](const __m128i q,const double xval) noexcept {
        const __m128 w=_mm_mul_ps(_mm_cvtepi32_ps(q),scales);
        const __m128d xv=_mm_set1_pd(xval);
        acc01=_mm_add_pd(acc01,_mm_mul_pd(_mm_cvtps_pd(w),xv));
        acc23=_mm_add_pd(acc23,_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(w,w)),xv));
    };

    __m128i mats[4];
    for (int g=0;g<4;++g) {
        std::int32_t u0,u1,u2,u3;
        std::memcpy(&u0,p0+g*4,4);
        std::memcpy(&u1,p1+g*4,4);
        std::memcpy(&u2,p2+g*4,4);
        std::memcpy(&u3,p3+g*4,4);
        const __m128i a01=_mm_unpacklo_epi8(_mm_cvtsi32_si128(u0),_mm_cvtsi32_si128(u1));
        const __m128i a23=_mm_unpacklo_epi8(_mm_cvtsi32_si128(u2),_mm_cvtsi32_si128(u3));
        const __m128i m=_mm_unpacklo_epi16(a01,a23);
        mats[g]=m;
        const __m128i lo=_mm_and_si128(m,mask0f);
        const __m128i lo01=_mm_unpacklo_epi8(lo,zero);
        const __m128i lo23=_mm_unpackhi_epi8(lo,zero);
        accum(_mm_sub_epi32(_mm_unpacklo_epi16(lo01,zero),eight),xd[g*4+0]);
        accum(_mm_sub_epi32(_mm_unpackhi_epi16(lo01,zero),eight),xd[g*4+1]);
        accum(_mm_sub_epi32(_mm_unpacklo_epi16(lo23,zero),eight),xd[g*4+2]);
        accum(_mm_sub_epi32(_mm_unpackhi_epi16(lo23,zero),eight),xd[g*4+3]);
    }
    for (int g=0;g<4;++g) {
        const __m128i hi=_mm_and_si128(_mm_srli_epi16(mats[g],4),mask0f);
        const __m128i hi01=_mm_unpacklo_epi8(hi,zero);
        const __m128i hi23=_mm_unpackhi_epi8(hi,zero);
        accum(_mm_sub_epi32(_mm_unpacklo_epi16(hi01,zero),eight),xd[16+g*4+0]);
        accum(_mm_sub_epi32(_mm_unpackhi_epi16(hi01,zero),eight),xd[16+g*4+1]);
        accum(_mm_sub_epi32(_mm_unpacklo_epi16(hi23,zero),eight),xd[16+g*4+2]);
        accum(_mm_sub_epi32(_mm_unpackhi_epi16(hi23,zero),eight),xd[16+g*4+3]);
    }
    return true;
}

std::optional<std::array<float,8>> ordered_q4_eight(const std::byte* src,Count units,
                                                    const double* xd) noexcept {
    constexpr Count blk=18;
    const Count stride=units*blk;
    const auto* r0=src;
    const auto* r1=r0+stride;
    const auto* r2=r1+stride;
    const auto* r3=r2+stride;
    const auto* r4=r3+stride;
    const auto* r5=r4+stride;
    const auto* r6=r5+stride;
    const auto* r7=r6+stride;
    const __m128i zero=_mm_setzero_si128();
    const __m128i mask0f=_mm_set1_epi8(0x0f);
    const __m128i eight=_mm_set1_epi32(8);
    __m128d a01=_mm_setzero_pd(),a23=_mm_setzero_pd();
    __m128d a45=_mm_setzero_pd(),a67=_mm_setzero_pd();
    for (Count b=0;b<units;++b) {
        const Count off=b*blk;
        const auto s0=decode_fp16(r0+off),s1=decode_fp16(r1+off),
                   s2=decode_fp16(r2+off),s3=decode_fp16(r3+off);
        const auto s4=decode_fp16(r4+off),s5=decode_fp16(r5+off),
                   s6=decode_fp16(r6+off),s7=decode_fp16(r7+off);
        if (!s0 || !s1 || !s2 || !s3 || !s4 || !s5 || !s6 || !s7) return {};
        const __m128 sc03=_mm_set_ps(*s3,*s2,*s1,*s0);
        const __m128 sc47=_mm_set_ps(*s7,*s6,*s5,*s4);
        const auto* p0=r0+off+2; const auto* p1=r1+off+2;
        const auto* p2=r2+off+2; const auto* p3=r3+off+2;
        const auto* p4=r4+off+2; const auto* p5=r5+off+2;
        const auto* p6=r6+off+2; const auto* p7=r7+off+2;
        const double* xb=xd+b*32;

        auto accum8=[&](const __m128i q03,const __m128i q47,const double xval) noexcept {
            const __m128 w03=_mm_mul_ps(_mm_cvtepi32_ps(q03),sc03);
            const __m128 w47=_mm_mul_ps(_mm_cvtepi32_ps(q47),sc47);
            const __m128d xv=_mm_set1_pd(xval);
            a01=_mm_add_pd(a01,_mm_mul_pd(_mm_cvtps_pd(w03),xv));
            a23=_mm_add_pd(a23,_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(w03,w03)),xv));
            a45=_mm_add_pd(a45,_mm_mul_pd(_mm_cvtps_pd(w47),xv));
            a67=_mm_add_pd(a67,_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(w47,w47)),xv));
        };

        __m128i m03[4],m47[4];
        for (int g=0;g<4;++g) {
            std::int32_t u0,u1,u2,u3,u4,u5,u6,u7;
            std::memcpy(&u0,p0+g*4,4); std::memcpy(&u1,p1+g*4,4);
            std::memcpy(&u2,p2+g*4,4); std::memcpy(&u3,p3+g*4,4);
            std::memcpy(&u4,p4+g*4,4); std::memcpy(&u5,p5+g*4,4);
            std::memcpy(&u6,p6+g*4,4); std::memcpy(&u7,p7+g*4,4);
            const __m128i x03=_mm_unpacklo_epi16(
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(u0),_mm_cvtsi32_si128(u1)),
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(u2),_mm_cvtsi32_si128(u3)));
            const __m128i x47=_mm_unpacklo_epi16(
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(u4),_mm_cvtsi32_si128(u5)),
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(u6),_mm_cvtsi32_si128(u7)));
            m03[g]=x03; m47[g]=x47;
            const __m128i l03=_mm_and_si128(x03,mask0f);
            const __m128i l47=_mm_and_si128(x47,mask0f);
            const __m128i l03_01=_mm_unpacklo_epi8(l03,zero),l03_23=_mm_unpackhi_epi8(l03,zero);
            const __m128i l47_01=_mm_unpacklo_epi8(l47,zero),l47_23=_mm_unpackhi_epi8(l47,zero);
            accum8(_mm_sub_epi32(_mm_unpacklo_epi16(l03_01,zero),eight),
                   _mm_sub_epi32(_mm_unpacklo_epi16(l47_01,zero),eight),xb[g*4+0]);
            accum8(_mm_sub_epi32(_mm_unpackhi_epi16(l03_01,zero),eight),
                   _mm_sub_epi32(_mm_unpackhi_epi16(l47_01,zero),eight),xb[g*4+1]);
            accum8(_mm_sub_epi32(_mm_unpacklo_epi16(l03_23,zero),eight),
                   _mm_sub_epi32(_mm_unpacklo_epi16(l47_23,zero),eight),xb[g*4+2]);
            accum8(_mm_sub_epi32(_mm_unpackhi_epi16(l03_23,zero),eight),
                   _mm_sub_epi32(_mm_unpackhi_epi16(l47_23,zero),eight),xb[g*4+3]);
        }
        for (int g=0;g<4;++g) {
            const __m128i h03=_mm_and_si128(_mm_srli_epi16(m03[g],4),mask0f);
            const __m128i h47=_mm_and_si128(_mm_srli_epi16(m47[g],4),mask0f);
            const __m128i h03_01=_mm_unpacklo_epi8(h03,zero),h03_23=_mm_unpackhi_epi8(h03,zero);
            const __m128i h47_01=_mm_unpacklo_epi8(h47,zero),h47_23=_mm_unpackhi_epi8(h47,zero);
            accum8(_mm_sub_epi32(_mm_unpacklo_epi16(h03_01,zero),eight),
                   _mm_sub_epi32(_mm_unpacklo_epi16(h47_01,zero),eight),xb[16+g*4+0]);
            accum8(_mm_sub_epi32(_mm_unpackhi_epi16(h03_01,zero),eight),
                   _mm_sub_epi32(_mm_unpackhi_epi16(h47_01,zero),eight),xb[16+g*4+1]);
            accum8(_mm_sub_epi32(_mm_unpacklo_epi16(h03_23,zero),eight),
                   _mm_sub_epi32(_mm_unpacklo_epi16(h47_23,zero),eight),xb[16+g*4+2]);
            accum8(_mm_sub_epi32(_mm_unpackhi_epi16(h03_23,zero),eight),
                   _mm_sub_epi32(_mm_unpackhi_epi16(h47_23,zero),eight),xb[16+g*4+3]);
        }
    }
    std::array<double,8> sums;
    _mm_storeu_pd(sums.data()+0,a01);
    _mm_storeu_pd(sums.data()+2,a23);
    _mm_storeu_pd(sums.data()+4,a45);
    _mm_storeu_pd(sums.data()+6,a67);
    for (double s:sums)
        if (std::abs(s)>std::numeric_limits<float>::max()) return {};
    return std::array{
        static_cast<float>(sums[0]),static_cast<float>(sums[1]),
        static_cast<float>(sums[2]),static_cast<float>(sums[3]),
        static_cast<float>(sums[4]),static_cast<float>(sums[5]),
        static_cast<float>(sums[6]),static_cast<float>(sums[7]),
    };
}

std::optional<std::array<float,4>> ordered_q4_four(const std::byte* src,Count units,
                                                   const double* xd) noexcept {
    constexpr Count blk=18;
    const Count stride=units*blk;
    const auto* r0=src;
    const auto* r1=r0+stride;
    const auto* r2=r1+stride;
    const auto* r3=r2+stride;
    __m128d a01=_mm_setzero_pd(),a23=_mm_setzero_pd();
    for (Count b=0;b<units;++b) {
        const Count off=b*blk;
        if (!q4_four_block(r0+off,r1+off,r2+off,r3+off,xd+b*32,a01,a23)) return {};
    }
    std::array<double,4> sums;
    _mm_storeu_pd(sums.data()+0,a01);
    _mm_storeu_pd(sums.data()+2,a23);
    for (double s:sums)
        if (std::abs(s)>std::numeric_limits<float>::max()) return {};
    return std::array{
        static_cast<float>(sums[0]),static_cast<float>(sums[1]),
        static_cast<float>(sums[2]),static_cast<float>(sums[3]),
    };
}

inline bool ordered_q4_block(const std::byte* unit,const double* xd,double& sum) noexcept {
    const auto scale=decode_fp16(unit);
    if (!scale) return false;
    const float sc=*scale;
    const auto* p=unit+2;
    for (int j=0;j<16;++j) {
        const int pair=std::to_integer<int>(p[j]);
        const float w=float((pair&15)-8)*sc;
        sum+=double(w)*xd[j];
    }
    for (int j=0;j<16;++j) {
        const int pair=std::to_integer<int>(p[j]);
        const float w=float((pair>>4)-8)*sc;
        sum+=double(w)*xd[j+16];
    }
    return true;
}

std::optional<std::array<float,4>> ordered_q8_four(const std::byte* src,Count units,
                                                   const double* xd) noexcept {
    constexpr Count blk=34;
    const Count stride=units*blk;
    const auto* r0=src;
    const auto* r1=r0+stride;
    const auto* r2=r1+stride;
    const auto* r3=r2+stride;
    const __m128i zero=_mm_setzero_si128();
    __m128d a01=_mm_setzero_pd(),a23=_mm_setzero_pd();
    for (Count b=0;b<units;++b) {
        const Count off=b*blk;
        const auto s0=decode_fp16(r0+off),s1=decode_fp16(r1+off),
                   s2=decode_fp16(r2+off),s3=decode_fp16(r3+off);
        if (!s0 || !s1 || !s2 || !s3) return {};
        const __m128 scales=_mm_set_ps(*s3,*s2,*s1,*s0);
        const auto* p0=r0+off+2;
        const auto* p1=r1+off+2;
        const auto* p2=r2+off+2;
        const auto* p3=r3+off+2;
        const double* xb=xd+b*32;
        auto accum=[&](const __m128i q,const double xval) noexcept {
            const __m128 w=_mm_mul_ps(_mm_cvtepi32_ps(q),scales);
            const __m128d xv=_mm_set1_pd(xval);
            a01=_mm_add_pd(a01,_mm_mul_pd(_mm_cvtps_pd(w),xv));
            a23=_mm_add_pd(a23,_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(w,w)),xv));
        };
        for (int g=0;g<8;++g) {
            std::int32_t u0,u1,u2,u3;
            std::memcpy(&u0,p0+g*4,4);
            std::memcpy(&u1,p1+g*4,4);
            std::memcpy(&u2,p2+g*4,4);
            std::memcpy(&u3,p3+g*4,4);
            const __m128i a01b=_mm_unpacklo_epi8(_mm_cvtsi32_si128(u0),_mm_cvtsi32_si128(u1));
            const __m128i a23b=_mm_unpacklo_epi8(_mm_cvtsi32_si128(u2),_mm_cvtsi32_si128(u3));
            const __m128i m=_mm_unpacklo_epi16(a01b,a23b);
            const __m128i sign=_mm_cmpgt_epi8(zero,m);
            const __m128i v01=_mm_unpacklo_epi8(m,sign);
            const __m128i v23=_mm_unpackhi_epi8(m,sign);
            accum(_mm_srai_epi32(_mm_unpacklo_epi16(zero,v01),16),xb[g*4+0]);
            accum(_mm_srai_epi32(_mm_unpackhi_epi16(zero,v01),16),xb[g*4+1]);
            accum(_mm_srai_epi32(_mm_unpacklo_epi16(zero,v23),16),xb[g*4+2]);
            accum(_mm_srai_epi32(_mm_unpackhi_epi16(zero,v23),16),xb[g*4+3]);
        }
    }
    std::array<double,4> sums;
    _mm_storeu_pd(sums.data()+0,a01);
    _mm_storeu_pd(sums.data()+2,a23);
    for (double s:sums)
        if (std::abs(s)>std::numeric_limits<float>::max()) return {};
    return std::array{
        static_cast<float>(sums[0]),static_cast<float>(sums[1]),
        static_cast<float>(sums[2]),static_cast<float>(sums[3]),
    };
}

inline bool ordered_q8_block(const std::byte* unit,const double* xd,double& sum) noexcept {
    const auto scale=decode_fp16(unit);
    if (!scale) return false;
    const float sc=*scale;
    const auto* p=unit+2;
    for (int j=0;j<32;++j) {
        const int v=static_cast<int>(static_cast<std::int8_t>(std::to_integer<std::uint8_t>(p[j])));
        sum+=double(float(v)*sc)*xd[j];
    }
    return true;
}

std::optional<std::array<float,8>> ordered_q8_eight(const std::byte* src,Count units,
                                                    const double* xd) noexcept {
    constexpr Count blk=34;
    const Count stride=units*blk;
    const auto* r0=src;
    const auto* r1=r0+stride;
    const auto* r2=r1+stride;
    const auto* r3=r2+stride;
    const auto* r4=r3+stride;
    const auto* r5=r4+stride;
    const auto* r6=r5+stride;
    const auto* r7=r6+stride;
    const __m128i zero=_mm_setzero_si128();
    __m128d a01=_mm_setzero_pd(),a23=_mm_setzero_pd();
    __m128d a45=_mm_setzero_pd(),a67=_mm_setzero_pd();
    for (Count b=0;b<units;++b) {
        const Count off=b*blk;
        const auto s0=decode_fp16(r0+off),s1=decode_fp16(r1+off),
                   s2=decode_fp16(r2+off),s3=decode_fp16(r3+off);
        const auto s4=decode_fp16(r4+off),s5=decode_fp16(r5+off),
                   s6=decode_fp16(r6+off),s7=decode_fp16(r7+off);
        if (!s0 || !s1 || !s2 || !s3 || !s4 || !s5 || !s6 || !s7) return {};
        const __m128 sc03=_mm_set_ps(*s3,*s2,*s1,*s0);
        const __m128 sc47=_mm_set_ps(*s7,*s6,*s5,*s4);
        const auto* p0=r0+off+2; const auto* p1=r1+off+2;
        const auto* p2=r2+off+2; const auto* p3=r3+off+2;
        const auto* p4=r4+off+2; const auto* p5=r5+off+2;
        const auto* p6=r6+off+2; const auto* p7=r7+off+2;
        const double* xb=xd+b*32;
        auto accum8=[&](const __m128i q03,const __m128i q47,const double xval) noexcept {
            const __m128 w03=_mm_mul_ps(_mm_cvtepi32_ps(q03),sc03);
            const __m128 w47=_mm_mul_ps(_mm_cvtepi32_ps(q47),sc47);
            const __m128d xv=_mm_set1_pd(xval);
            a01=_mm_add_pd(a01,_mm_mul_pd(_mm_cvtps_pd(w03),xv));
            a23=_mm_add_pd(a23,_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(w03,w03)),xv));
            a45=_mm_add_pd(a45,_mm_mul_pd(_mm_cvtps_pd(w47),xv));
            a67=_mm_add_pd(a67,_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(w47,w47)),xv));
        };
        for (int g=0;g<8;++g) {
            std::int32_t u0,u1,u2,u3,u4,u5,u6,u7;
            std::memcpy(&u0,p0+g*4,4); std::memcpy(&u1,p1+g*4,4);
            std::memcpy(&u2,p2+g*4,4); std::memcpy(&u3,p3+g*4,4);
            std::memcpy(&u4,p4+g*4,4); std::memcpy(&u5,p5+g*4,4);
            std::memcpy(&u6,p6+g*4,4); std::memcpy(&u7,p7+g*4,4);
            const __m128i m03=_mm_unpacklo_epi16(
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(u0),_mm_cvtsi32_si128(u1)),
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(u2),_mm_cvtsi32_si128(u3)));
            const __m128i m47=_mm_unpacklo_epi16(
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(u4),_mm_cvtsi32_si128(u5)),
                _mm_unpacklo_epi8(_mm_cvtsi32_si128(u6),_mm_cvtsi32_si128(u7)));
            const __m128i sg03=_mm_cmpgt_epi8(zero,m03);
            const __m128i sg47=_mm_cmpgt_epi8(zero,m47);
            const __m128i v03_01=_mm_unpacklo_epi8(m03,sg03),v03_23=_mm_unpackhi_epi8(m03,sg03);
            const __m128i v47_01=_mm_unpacklo_epi8(m47,sg47),v47_23=_mm_unpackhi_epi8(m47,sg47);
            accum8(_mm_srai_epi32(_mm_unpacklo_epi16(zero,v03_01),16),
                   _mm_srai_epi32(_mm_unpacklo_epi16(zero,v47_01),16),xb[g*4+0]);
            accum8(_mm_srai_epi32(_mm_unpackhi_epi16(zero,v03_01),16),
                   _mm_srai_epi32(_mm_unpackhi_epi16(zero,v47_01),16),xb[g*4+1]);
            accum8(_mm_srai_epi32(_mm_unpacklo_epi16(zero,v03_23),16),
                   _mm_srai_epi32(_mm_unpacklo_epi16(zero,v47_23),16),xb[g*4+2]);
            accum8(_mm_srai_epi32(_mm_unpackhi_epi16(zero,v03_23),16),
                   _mm_srai_epi32(_mm_unpackhi_epi16(zero,v47_23),16),xb[g*4+3]);
        }
    }
    std::array<double,8> sums;
    _mm_storeu_pd(sums.data()+0,a01);
    _mm_storeu_pd(sums.data()+2,a23);
    _mm_storeu_pd(sums.data()+4,a45);
    _mm_storeu_pd(sums.data()+6,a67);
    for (double s:sums)
        if (std::abs(s)>std::numeric_limits<float>::max()) return {};
    return std::array{
        static_cast<float>(sums[0]),static_cast<float>(sums[1]),
        static_cast<float>(sums[2]),static_cast<float>(sums[3]),
        static_cast<float>(sums[4]),static_cast<float>(sums[5]),
        static_cast<float>(sums[6]),static_cast<float>(sums[7]),
    };
}

inline __m128i transpose4x4(const std::byte* p0,const std::byte* p1,
                            const std::byte* p2,const std::byte* p3) noexcept {
    std::int32_t u0,u1,u2,u3;
    std::memcpy(&u0,p0,4);
    std::memcpy(&u1,p1,4);
    std::memcpy(&u2,p2,4);
    std::memcpy(&u3,p3,4);
    const __m128i a01=_mm_unpacklo_epi8(_mm_cvtsi32_si128(u0),_mm_cvtsi32_si128(u1));
    const __m128i a23=_mm_unpacklo_epi8(_mm_cvtsi32_si128(u2),_mm_cvtsi32_si128(u3));
    return _mm_unpacklo_epi16(a01,a23);
}

inline std::pair<Word,Word> affine_k_factors(const std::byte* f,Count g) noexcept {
    auto b=[&](Count at){ return std::to_integer<Word>(f[at]); };
    if (g<4) return {b(g)&63U,b(g+4)&63U};
    const Word low=b(g+4);
    return {(low&15U)|((b(g-4)>>6)<<4),(low>>4)|((b(g)>>6)<<4)};
}

template<unsigned Bits>
std::optional<std::array<float,4>> ordered_affine_k_four(const std::byte* src,Count units,
                                                         const double* xd) noexcept {
    static_assert(Bits==4 || Bits==5);
    constexpr Count low_off=Bits==5 ? 48 : 16;
    constexpr Count blk=low_off+128;
    const Count stride=units*blk;
    const auto* r0=src;
    const auto* r1=r0+stride;
    const auto* r2=r1+stride;
    const auto* r3=r2+stride;
    const __m128i zero=_mm_setzero_si128();
    const __m128i mask0f=_mm_set1_epi8(0x0f);
    const __m128i mask01=_mm_set1_epi8(0x01);
    __m128d a01=_mm_setzero_pd(),a23=_mm_setzero_pd();
    for (Count b=0;b<units;++b) {
        const Count off=b*blk;
        const auto* u0=r0+off; const auto* u1=r1+off;
        const auto* u2=r2+off; const auto* u3=r3+off;
        const auto d0=decode_fp16(u0),d1=decode_fp16(u1),d2=decode_fp16(u2),d3=decode_fp16(u3);
        const auto m0=decode_fp16(u0+2),m1=decode_fp16(u1+2),m2=decode_fp16(u2+2),m3=decode_fp16(u3+2);
        if (!d0 || !d1 || !d2 || !d3 || !m0 || !m1 || !m2 || !m3) return {};
        const __m128 dv=_mm_set_ps(*d3,*d2,*d1,*d0);
        const __m128 mv=_mm_set_ps(*m3,*m2,*m1,*m0);
        const double* xb=xd+b*256;

        __m128i qh_m[8];
        if constexpr (Bits==5) {
            for (int k=0;k<8;++k)
                qh_m[k]=transpose4x4(u0+16+k*4,u1+16+k*4,u2+16+k*4,u3+16+k*4);
        }

        auto accum=[&](const __m128i q,const __m128 dg,const __m128 bg,const double xval) noexcept {
            const __m128 w=_mm_sub_ps(_mm_mul_ps(dg,_mm_cvtepi32_ps(q)),bg);
            const __m128d xv=_mm_set1_pd(xval);
            a01=_mm_add_pd(a01,_mm_mul_pd(_mm_cvtps_pd(w),xv));
            a23=_mm_add_pd(a23,_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(w,w)),xv));
        };

        for (Count pair=0;pair<4;++pair) {
            const Count g0=pair*2, g1=pair*2+1;
            const auto [s0_0,b0_0]=affine_k_factors(u0+4,g0);
            const auto [s1_0,b1_0]=affine_k_factors(u1+4,g0);
            const auto [s2_0,b2_0]=affine_k_factors(u2+4,g0);
            const auto [s3_0,b3_0]=affine_k_factors(u3+4,g0);
            const __m128 dg0=_mm_mul_ps(dv,_mm_set_ps(float(s3_0),float(s2_0),float(s1_0),float(s0_0)));
            const __m128 bg0=_mm_mul_ps(mv,_mm_set_ps(float(b3_0),float(b2_0),float(b1_0),float(b0_0)));

            const auto [s0_1,b0_1]=affine_k_factors(u0+4,g1);
            const auto [s1_1,b1_1]=affine_k_factors(u1+4,g1);
            const auto [s2_1,b2_1]=affine_k_factors(u2+4,g1);
            const auto [s3_1,b3_1]=affine_k_factors(u3+4,g1);
            const __m128 dg1=_mm_mul_ps(dv,_mm_set_ps(float(s3_1),float(s2_1),float(s1_1),float(s0_1)));
            const __m128 bg1=_mm_mul_ps(mv,_mm_set_ps(float(b3_1),float(b2_1),float(b1_1),float(b0_1)));

            const Count qoff=low_off+pair*32;
            __m128i qs_m[8];
            const double* xp0=xb+g0*32;
            for (int k=0;k<8;++k) {
                const __m128i m=transpose4x4(u0+qoff+k*4,u1+qoff+k*4,u2+qoff+k*4,u3+qoff+k*4);
                qs_m[k]=m;
                __m128i code=_mm_and_si128(m,mask0f);
                if constexpr (Bits==5) {
                    const __m128i hb=_mm_and_si128(_mm_srli_epi16(qh_m[k],static_cast<int>(g0)),mask01);
                    code=_mm_or_si128(code,_mm_slli_epi16(hb,4));
                }
                const __m128i c01=_mm_unpacklo_epi8(code,zero);
                const __m128i c23=_mm_unpackhi_epi8(code,zero);
                accum(_mm_unpacklo_epi16(c01,zero),dg0,bg0,xp0[k*4+0]);
                accum(_mm_unpackhi_epi16(c01,zero),dg0,bg0,xp0[k*4+1]);
                accum(_mm_unpacklo_epi16(c23,zero),dg0,bg0,xp0[k*4+2]);
                accum(_mm_unpackhi_epi16(c23,zero),dg0,bg0,xp0[k*4+3]);
            }
            const double* xp1=xb+g1*32;
            for (int k=0;k<8;++k) {
                __m128i code=_mm_and_si128(_mm_srli_epi16(qs_m[k],4),mask0f);
                if constexpr (Bits==5) {
                    const __m128i hb=_mm_and_si128(_mm_srli_epi16(qh_m[k],static_cast<int>(g1)),mask01);
                    code=_mm_or_si128(code,_mm_slli_epi16(hb,4));
                }
                const __m128i c01=_mm_unpacklo_epi8(code,zero);
                const __m128i c23=_mm_unpackhi_epi8(code,zero);
                accum(_mm_unpacklo_epi16(c01,zero),dg1,bg1,xp1[k*4+0]);
                accum(_mm_unpackhi_epi16(c01,zero),dg1,bg1,xp1[k*4+1]);
                accum(_mm_unpacklo_epi16(c23,zero),dg1,bg1,xp1[k*4+2]);
                accum(_mm_unpackhi_epi16(c23,zero),dg1,bg1,xp1[k*4+3]);
            }
        }
    }
    std::array<double,4> sums;
    _mm_storeu_pd(sums.data()+0,a01);
    _mm_storeu_pd(sums.data()+2,a23);
    for (double s:sums)
        if (std::abs(s)>std::numeric_limits<float>::max()) return {};
    return std::array{
        static_cast<float>(sums[0]),static_cast<float>(sums[1]),
        static_cast<float>(sums[2]),static_cast<float>(sums[3]),
    };
}

template<unsigned Bits>
inline bool ordered_affine_k_block(const std::byte* unit,const double* xd,double& sum) noexcept {
    static_assert(Bits==4 || Bits==5);
    constexpr Count low_off=Bits==5 ? 48 : 16;
    const auto d=decode_fp16(unit);
    const auto dmin=decode_fp16(unit+2);
    if (!d || !dmin) return false;
    const float dv=*d, mv=*dmin;
    for (Count g=0;g<8;++g) {
        const auto [s,m]=affine_k_factors(unit+4,g);
        const float dg=dv*float(s), bg=mv*float(m);
        const auto* data=unit+low_off+(g/2)*32;
        const Word shift=static_cast<Word>((g%2)*4);
        const double* xb=xd+g*32;
        for (Count i=0;i<32;++i) {
            Word code=(std::to_integer<Word>(data[i])>>shift)&15U;
            if constexpr (Bits==5) code|=((std::to_integer<Word>(unit[16+i])>>g)&1U)<<4;
            const float w=dg*float(code)-bg;
            sum+=double(w)*xb[i];
        }
    }
    return true;
}

std::optional<std::array<float,4>> ordered_q6k_four(const std::byte* src,Count units,
                                                    const double* xd) noexcept {
    constexpr Count blk=210;
    const Count stride=units*blk;
    const auto* r0=src;
    const auto* r1=r0+stride;
    const auto* r2=r1+stride;
    const auto* r3=r2+stride;
    const __m128i zero=_mm_setzero_si128();
    const __m128i mask0f=_mm_set1_epi8(0x0f);
    const __m128i mask03=_mm_set1_epi8(0x03);
    const __m128i bias32=_mm_set1_epi32(32);
    __m128d a01=_mm_setzero_pd(),a23=_mm_setzero_pd();
    for (Count b=0;b<units;++b) {
        const Count off=b*blk;
        const auto* u0=r0+off; const auto* u1=r1+off;
        const auto* u2=r2+off; const auto* u3=r3+off;
        const auto d0=decode_fp16(u0+208),d1=decode_fp16(u1+208),
                   d2=decode_fp16(u2+208),d3=decode_fp16(u3+208);
        if (!d0 || !d1 || !d2 || !d3) return {};
        const __m128 dv=_mm_set_ps(*d3,*d2,*d1,*d0);
        const double* xb=xd+b*256;
        auto accum=[&](const __m128i q,const __m128 factor,const double xval) noexcept {
            const __m128 w=_mm_mul_ps(factor,_mm_cvtepi32_ps(_mm_sub_epi32(q,bias32)));
            const __m128d xv=_mm_set1_pd(xval);
            a01=_mm_add_pd(a01,_mm_mul_pd(_mm_cvtps_pd(w),xv));
            a23=_mm_add_pd(a23,_mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(w,w)),xv));
        };
        auto s8=[](const std::byte* u,Count idx) noexcept -> float {
            return float(static_cast<int>(static_cast<std::int8_t>(std::to_integer<std::uint8_t>(u[idx]))));
        };
        for (Count g=0;g<8;++g) {
            const Count lo_off=(g/4)*64+(g%2)*32;
            const Count hi_off=128+(g/4)*32;
            const int lo_shift=static_cast<int>((g%4/2)*4);
            const int hi_shift=static_cast<int>((g%4)*2);
            const double* xg=xb+g*32;
            for (Count part=0;part<2;++part) {
                const Count sc_idx=192+2*g+part;
                const __m128 factor=_mm_mul_ps(dv,_mm_set_ps(s8(u3,sc_idx),s8(u2,sc_idx),
                                                             s8(u1,sc_idx),s8(u0,sc_idx)));
                const Count base=part*16;
                for (int k=0;k<4;++k) {
                    const Count j=base+static_cast<Count>(k*4);
                    const __m128i ml=transpose4x4(u0+lo_off+j,u1+lo_off+j,u2+lo_off+j,u3+lo_off+j);
                    const __m128i mh=transpose4x4(u0+hi_off+j,u1+hi_off+j,u2+hi_off+j,u3+hi_off+j);
                    const __m128i lo=_mm_and_si128(_mm_srli_epi16(ml,lo_shift),mask0f);
                    const __m128i hi=_mm_and_si128(_mm_srli_epi16(mh,hi_shift),mask03);
                    const __m128i code=_mm_or_si128(lo,_mm_slli_epi16(hi,4));
                    const __m128i c01=_mm_unpacklo_epi8(code,zero);
                    const __m128i c23=_mm_unpackhi_epi8(code,zero);
                    accum(_mm_unpacklo_epi16(c01,zero),factor,xg[j+0]);
                    accum(_mm_unpackhi_epi16(c01,zero),factor,xg[j+1]);
                    accum(_mm_unpacklo_epi16(c23,zero),factor,xg[j+2]);
                    accum(_mm_unpackhi_epi16(c23,zero),factor,xg[j+3]);
                }
            }
        }
    }
    std::array<double,4> sums;
    _mm_storeu_pd(sums.data()+0,a01);
    _mm_storeu_pd(sums.data()+2,a23);
    for (double s:sums)
        if (std::abs(s)>std::numeric_limits<float>::max()) return {};
    return std::array{
        static_cast<float>(sums[0]),static_cast<float>(sums[1]),
        static_cast<float>(sums[2]),static_cast<float>(sums[3]),
    };
}

inline bool ordered_q6k_block(const std::byte* unit,const double* xd,double& sum) noexcept {
    const auto d=decode_fp16(unit+208);
    if (!d) return false;
    const float dv=*d;
    for (Count g=0;g<8;++g) {
        const auto* low=unit+(g/4)*64+(g%2)*32;
        const auto* high=unit+128+(g/4)*32;
        const Word lo_shift=static_cast<Word>((g%4/2)*4);
        const Word hi_shift=static_cast<Word>((g%4)*2);
        const double* xg=xd+g*32;
        for (Count part=0;part<2;++part) {
            const int sc=static_cast<int>(static_cast<std::int8_t>(std::to_integer<std::uint8_t>(unit[192+2*g+part])));
            const float factor=dv*float(sc);
            for (Count j=part*16;j<(part+1)*16;++j) {
                const Word lo=(std::to_integer<Word>(low[j])>>lo_shift)&15U;
                const Word hi=(std::to_integer<Word>(high[j])>>hi_shift)&3U;
                const float w=factor*float(int(lo|(hi<<4))-32);
                sum+=double(w)*xg[j];
            }
        }
    }
    return true;
}

// SIMD lanes are independent rows, not partial sums of one row. The scalar
// loop handles malformed data and overflow in the original row/error order.
std::optional<std::array<float,4>> ordered_head_four(const std::byte* src,
                                                    std::span<const float> x) noexcept {
    const auto stride=x.size()*sizeof(Word);
    const auto* row1=src+stride;
    const auto* row2=row1+stride;
    const auto* row3=row2+stride;
    const auto exponent=_mm_set1_epi32(0x7f800000);
    auto low=_mm_setzero_pd(),high=_mm_setzero_pd();
    for (Count j=0;j<x.size();++j) {
        const Count at=j*sizeof(Word);
        std::int32_t a,b,c,d;
        std::memcpy(&a,src+at,sizeof(a));
        std::memcpy(&b,row1+at,sizeof(b));
        std::memcpy(&c,row2+at,sizeof(c));
        std::memcpy(&d,row3+at,sizeof(d));
        const auto weights=_mm_set_epi32(d,c,b,a);
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_and_si128(weights,exponent),exponent)))
            return {};
        const auto f=_mm_castsi128_ps(weights);
        const auto v=_mm_set1_pd(double(x[j]));
        low=_mm_add_pd(low,_mm_mul_pd(v,_mm_cvtps_pd(f)));
        high=_mm_add_pd(high,_mm_mul_pd(v,_mm_cvtps_pd(_mm_movehl_ps(f,f))));
    }
    std::array<double,4> sums;
    _mm_storeu_pd(sums.data(),low);
    _mm_storeu_pd(sums.data()+2,high);
    for (double sum:sums)
        if (std::abs(sum)>std::numeric_limits<float>::max()) return {};
    return std::array{static_cast<float>(sums[0]),static_cast<float>(sums[1]),
                      static_cast<float>(sums[2]),static_cast<float>(sums[3])};
}

Result<Vector> evaluate(const wt::Store& store,const Request& req,Options opts,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return reject(E::cancelled);
    const auto spec=plan_for(store,req,opts);
    if (!spec) return std::unexpected(spec.error());
    const auto [code,size,chunk,cols,rows,direct,kdot,q4fast,q8fast,q4kfast,q5kfast,q6kfast]=*spec;
    // Live/cancellable requests keep the established 1024-element polling cadence.
    const bool head4=direct && !stop.stop_possible();
    const auto* quant=packed::find(code);
    const Count units=quant ? cols/quant->columns() : cols;
    const Count length=req.multiply ? rows*units : units;
    const Count base=req.row*units;
    try {
        Vector result(req.multiply ? rows : cols);
        std::vector<double> xdouble;
        if (q4fast || q8fast || q4kfast || q5kfast || q6kfast) {
            xdouble.resize(cols);
            for (Count j=0;j<cols;++j) xdouble[j]=double(req.input[j]);
        }
        Count column=0, out=0;
        double sum=0;
        auto finish_row=[&]() -> Result<void> {
            if (std::abs(sum)>std::numeric_limits<float>::max()) return reject(E::output_overflow);
            result[out++]=static_cast<float>(sum);
            column=0;
            sum=0;
            return {};
        };
        auto consume=[&](float weight) -> Result<void> {
            if (!req.multiply) {
                result[out++]=weight;
                return {};
            }
            sum=opts.reduce(sum,weight,req.input[column]);
            if (!std::isfinite(sum)) return reject(E::nonfinite_accumulator);
            if (++column==cols) return finish_row();
            return {};
        };
        for (Count at=0;at<length;) {
            const Count n=std::min(length-at,chunk);
            const auto window=store.read(req.name,{(at+base)*size,n*size},stop);
            if (!window) {
                if (window.error().code==wt::Error::cancelled) return reject(E::cancelled);
                return std::unexpected(Failure{E::storage,window.error()});
            }
            const auto payload=window->bytes();
            if (direct) {
                // Preserve column order, including partial rows across windows.
                // Two finite binary32 factors and <=2^20 terms cannot overflow binary64.
                for (Count i=0;i<n;) {
                    if (!(i%1024) && stop.stop_requested()) return reject(E::cancelled);
                    if (head4 && !column && n-i>=4*cols) {
                        if (const auto block=ordered_head_four(payload.data()+i*sizeof(Word),req.input)) {
                            for (float val:*block) result[out++]=val;
                            i+=4*cols;
                            continue;
                        }
                    }
                    const Count count=std::min({n-i,cols-column,1024-i%1024});
                    const auto* src=payload.data()+i*sizeof(Word);
                    const auto* x=req.input.data()+column;
                    for (Count j=0;j<count;++j) {
                        Word bits;
                        std::memcpy(&bits,src+j*sizeof(Word),sizeof(Word));
                        if (!finite_bits(bits)) return reject(E::nonfinite_weight);
                        sum=ordered(sum,std::bit_cast<float>(bits),x[j]);
                    }
                    i+=count;
                    column+=count;
                    if (column==cols) {
                        if (const auto r=finish_row(); !r) return std::unexpected(r.error());
                    }
                }
                at+=n;
                continue;
            }
            if (q4fast) {
                const bool simd_rows=!stop.stop_possible() || units<=1024;
                for (Count i=0;i<n;) {
                    if (stop.stop_requested()) return reject(E::cancelled);
                    if (simd_rows && !column && n-i>=8*units) {
                        if (const auto block=ordered_q4_eight(payload.data()+i*size,units,xdouble.data())) {
                            for (float val:*block) result[out++]=val;
                            i+=8*units;
                            continue;
                        }
                    }
                    if (simd_rows && !column && n-i>=4*units) {
                        if (const auto block=ordered_q4_four(payload.data()+i*size,units,xdouble.data())) {
                            for (float val:*block) result[out++]=val;
                            i+=4*units;
                            continue;
                        }
                    }
                    const auto* unit=payload.data()+i*size;
                    if (!ordered_q4_block(unit,xdouble.data()+column,sum)) {
                        const auto block=quant->unpack(payload.subspan(i*size,size),0,opts,stop);
                        if (!block) return std::unexpected(block.error());
                        for (float value:*block)
                            if (const auto r=consume(value); !r) return std::unexpected(r.error());
                    } else {
                        column+=32;
                        if (column==cols) {
                            if (const auto r=finish_row(); !r) return std::unexpected(r.error());
                        }
                    }
                    ++i;
                }
                at+=n;
                continue;
            }
            if (q8fast) {
                const bool simd_rows=!stop.stop_possible() || units<=1024;
                for (Count i=0;i<n;) {
                    if (stop.stop_requested()) return reject(E::cancelled);
                    if (simd_rows && !column && n-i>=8*units) {
                        if (const auto block=ordered_q8_eight(payload.data()+i*size,units,xdouble.data())) {
                            for (float val:*block) result[out++]=val;
                            i+=8*units;
                            continue;
                        }
                    }
                    if (simd_rows && !column && n-i>=4*units) {
                        if (const auto block=ordered_q8_four(payload.data()+i*size,units,xdouble.data())) {
                            for (float val:*block) result[out++]=val;
                            i+=4*units;
                            continue;
                        }
                    }
                    const auto* unit=payload.data()+i*size;
                    if (!ordered_q8_block(unit,xdouble.data()+column,sum)) {
                        const auto block=quant->unpack(payload.subspan(i*size,size),0,opts,stop);
                        if (!block) return std::unexpected(block.error());
                        for (float value:*block)
                            if (const auto r=consume(value); !r) return std::unexpected(r.error());
                    } else {
                        column+=32;
                        if (column==cols) {
                            if (const auto r=finish_row(); !r) return std::unexpected(r.error());
                        }
                    }
                    ++i;
                }
                at+=n;
                continue;
            }
            if (q4kfast || q5kfast || q6kfast) {
                const bool simd_rows=!stop.stop_possible() || units<=1024;
                for (Count i=0;i<n;) {
                    if (stop.stop_requested()) return reject(E::cancelled);
                    if (simd_rows && !column && n-i>=4*units) {
                        const auto block=q4kfast
                            ? ordered_affine_k_four<4>(payload.data()+i*size,units,xdouble.data())
                            : (q5kfast
                                ? ordered_affine_k_four<5>(payload.data()+i*size,units,xdouble.data())
                                : ordered_q6k_four(payload.data()+i*size,units,xdouble.data()));
                        if (block) {
                            for (float val:*block) result[out++]=val;
                            i+=4*units;
                            continue;
                        }
                    }
                    const auto* unit=payload.data()+i*size;
                    const bool ok=q4kfast
                        ? ordered_affine_k_block<4>(unit,xdouble.data()+column,sum)
                        : (q5kfast
                            ? ordered_affine_k_block<5>(unit,xdouble.data()+column,sum)
                            : ordered_q6k_block(unit,xdouble.data()+column,sum));
                    if (!ok) {
                        const auto raw_unit=payload.subspan(i*size,size);
                        for (Count part=0;part<quant->segments;++part) {
                            const auto block=quant->unpack(raw_unit,part,opts,stop);
                            if (!block) return std::unexpected(block.error());
                            for (float value:*block)
                                if (const auto r=consume(value); !r) return std::unexpected(r.error());
                        }
                    } else {
                        column+=256;
                        if (column==cols) {
                            if (const auto r=finish_row(); !r) return std::unexpected(r.error());
                        }
                    }
                    ++i;
                }
                at+=n;
                continue;
            }
            for (Count i=0;i<n;++i) {
                if (!(i%1024) && stop.stop_requested()) return reject(E::cancelled);
                if (quant) {
                    const auto unit=payload.subspan(i*size,size);
                    for (Count part=0;part<quant->segments;++part) {
                        const auto block=quant->unpack(unit,part,opts,stop);
                        if (!block) return std::unexpected(block.error());
                        if (kdot) {
                            // K rows contain whole 32-value segments. The existing unpacker
                            // checks the scales first; finite FP16 scales and bounded codes
                            // yield finite F32 values. Keep a single ordered F64 accumulator.
                            const auto* x=req.input.data()+column;
                            for (Count j=0;j<block->size();++j) sum=ordered(sum,(*block)[j],x[j]);
                            column+=block->size();
                            if (column==cols) {
                                if (const auto r=finish_row(); !r) return std::unexpected(r.error());
                            }
                        } else {
                            for (float value:*block)
                                if (const auto r=consume(value); !r) return std::unexpected(r.error());
                        }
                    }
                } else {
                    const auto value=scalar(code,payload.data()+i*size);
                    if (!value) return std::unexpected(value.error());
                    if (const auto r=consume(*value); !r) return std::unexpected(r.error());
                }
            }
            at+=n;
        }
        if (stop.stop_requested()) return reject(E::cancelled);
        return result;
    } catch (const std::bad_alloc&) { return reject(E::allocation_failed); }
      catch (...) { return reject(E::internal_error); }
}
} // namespace

double ordered(double sum,float weight,float x) noexcept { return sum+double(weight)*double(x); }
double fused(double sum,float weight,float x) noexcept { return std::fma(double(weight),double(x),sum); }

Result<float> decode(Word code,Bytes data) noexcept {
    if (!environment_ok()) return reject(E::floating_environment);
    if (!width(code)) return reject(E::unsupported_layout);
    if (width(code)!=data.size()) return reject(E::invalid_width);
    return scalar(code,data.data());
}

Result<Vector> read_row(const wt::Store& s,View name,Count row,Options opts,std::stop_token stop) noexcept {
    return evaluate(s,{name,false,row,{}},opts,stop);
}
Result<Vector> matvec(const wt::Store& s,View name,std::span<const float> x,
                      Options opts,std::stop_token stop) noexcept {
    return evaluate(s,{name,true,0,x},opts,stop);
}
View reason(Failure f) noexcept {
    switch (f.code) {
    case E::cancelled: return "cancelled";
    case E::floating_environment: return "floating_environment";
    case E::invalid_limits: return "invalid_limits";
    case E::invalid_width: return "invalid_width";
    case E::unsupported_layout: return "unsupported_layout";
    case E::store_closed: return "store_closed";
    case E::unknown_tensor: return "unknown_tensor";
    case E::invalid_rank: return "invalid_rank";
    case E::invalid_row: return "invalid_row";
    case E::window_too_small: return "window_too_small";
    case E::dimension_limit: return "dimension_limit";
    case E::invalid_shape: return "invalid_shape";
    case E::storage: return wt::reason(f.storage);
    case E::nonfinite_input: return "nonfinite_input";
    case E::nonfinite_weight: return "nonfinite_weight";
    case E::nonfinite_accumulator: return "nonfinite_accumulator";
    case E::output_overflow: return "output_overflow";
    case E::allocation_failed: return "allocation_failed";
    case E::internal_error: return "internal_error";
    }
    return "internal_error";
}
} // namespace titan::numeric::v1

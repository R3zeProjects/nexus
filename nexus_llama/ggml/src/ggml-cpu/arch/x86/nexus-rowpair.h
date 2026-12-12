// One-token Q4_0 / Q5_0 / Q8_0 row pairs on AVX-512 BW + VNNI.
// Treat weights as offset binary. The same Q8_0 activation is multiplied
// by thousands of rows: hoist each group-of-four zero-point correction
// out of that loop. Each half-register still accumulates precisely the
// eight lanes of one ggml dot, in the same fp32 order and with one FMA.
#pragma once
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__) && defined(__AVX2__) && !defined(GGML_NEXUS_PORTABLE_K)
#include <immintrin.h>
#define GGML_NEXUS_PAIR_0 1
static inline float nx_pair_sum(__m256 v) {
    __m128 s=_mm_add_ps(_mm256_extractf128_ps(v,1),_mm256_castps256_ps128(v));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_movehdup_ps(s)));
}
static inline __m512i nx_pair_unpack(const uint8_t * a,const uint8_t * b, int bias) {
    if (bias==128) {
        const __m512i q=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(a+2))),
                                                   _mm256_loadu_si256((const __m256i *)(b+2)),1);
        return _mm512_xor_si512(q,_mm512_set1_epi8((char)0x80));
    }
    const int off=bias==16 ? 6 : 2;
    __m512i q=_mm512_inserti32x4(_mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)(a+off))),
                                 _mm_loadu_si128((const __m128i *)(b+off)),2);
    q=_mm512_permutex_epi64(q,_MM_SHUFFLE(1,0,1,0));
    q=_mm512_and_si512(_mm512_mask_srli_epi16(q,0xff00ff00u,q,4),_mm512_set1_epi8(15));
    if (bias==16) {
        uint32_t h0,h1;
        memcpy(&h0,a+2,4); memcpy(&h1,b+2,4);
        q=_mm512_mask_add_epi8(q,((uint64_t)h1<<32)|h0,q,_mm512_set1_epi8(16));
    }
    return q;
}
static inline __m512 nx_pair_fma(const uint8_t * a, const uint8_t * b, const int bias,
                               __m512i act, __m512i corr, float scale, __m512 acc) {
    ggml_fp16_t da,db;
    memcpy(&da,a,2);memcpy(&db,b,2);
    const __m512 d=_mm512_mask_blend_ps(0xff00u,_mm512_set1_ps(GGML_CPU_FP16_TO_FP32(da)*scale),
                                       _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(db)*scale));
    const __m512i dot=_mm512_dpbusd_epi32(corr,nx_pair_unpack(a,b,bias),act);
    return _mm512_fmadd_ps(d,_mm512_cvtepi32_ps(dot),acc);
}
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline void nx_rowpair_run(
        const struct ggml_tensor * w, const block_q8_0 * y, float * out, int64_t first, int64_t end,
        const int bias, const int bs) {
    const int blocks=(int)(w->ne[0]/QK8_0);
    const size_t stride=w->nb[1];
    const unsigned char * base=(const unsigned char *)w->data;
    __m256i correction[4096/QK8_0];
    float scale[4096/QK8_0];
    const __m256i zero=_mm256_setzero_si256();
    for (int i=0;i<blocks;++i) {
        const __m256i v=_mm256_loadu_si256((const __m256i *)y[i].qs);
        // Preserve the signed-byte corner case in the upstream AVX2 helper.
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,_mm256_set1_epi8((char)0x80)))) {
            for (int64_t r=first;r<end;++r)
                type_traits_cpu[w->type].vec_dot((int)w->ne[0],out+r,0,base+r*stride,0,y,0,1);
            return;
        }
        correction[i]=_mm256_sub_epi32(zero,_mm256_dpbusd_epi32(zero,_mm256_set1_epi8((char)bias),v));
        scale[i]=GGML_CPU_FP16_TO_FP32(y[i].d);
    }
    int64_t r=first;
    for (;r+3<end;r+=4) {
        const unsigned char * p=base+r*stride;
        __m512 ab=_mm512_setzero_ps(),cd=ab;
        for (int i=0;i<blocks;++i,p+=bs) {
            const __m512i act=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)y[i].qs));
            const __m512i corr=_mm512_broadcast_i64x4(correction[i]);
            ab=nx_pair_fma(p,p+stride,bias,act,corr,scale[i],ab);
            cd=nx_pair_fma(p+2*stride,p+3*stride,bias,act,corr,scale[i],cd);
        }
        out[r+0]=nx_pair_sum(_mm512_castps512_ps256(ab));
        out[r+1]=nx_pair_sum(_mm512_extractf32x8_ps(ab,1));
        out[r+2]=nx_pair_sum(_mm512_castps512_ps256(cd));
        out[r+3]=nx_pair_sum(_mm512_extractf32x8_ps(cd,1));
    }
    for (;r<end;++r) type_traits_cpu[w->type].vec_dot((int)w->ne[0],out+r,0,base+r*stride,0,y,0,1);
}
#endif

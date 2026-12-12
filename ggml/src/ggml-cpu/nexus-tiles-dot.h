// Strict TILES control for AVX2 single-column products. Keep the original
// scalar subgroup extraction; never use the stock integer activation path.
// Included only when the explicit factor-decode build option is OFF.
#pragma once
NX_ROW_INLINE void nx_t_sum32(nx_weight_sum * s, const float * a, float * dst, int base, int lane,
                              __m256i code, float d0, float d1, float shift) {
    nx_w_sum32(s,a,dst,base,lane,code,GGML_F32_VEC_SET1(d0),GGML_F32_VEC_SET1(d1),
               GGML_F32_VEC_SET1(shift),true);
}
NX_ROW_INLINE void nx_t_scale(int j, const uint8_t * meta, int * sc, int * min) {
    if (j<4) { *sc=meta[j]&63;*min=meta[j+4]&63; }
    else { *sc=(meta[j+4]&15)|((meta[j-4]>>6)<<4);
           *min=(meta[j+4]>>4)|((meta[j]>>6)<<4); }
}
NX_ROW_INLINE __m256i nx_t_affine_bits(__m256i nibble, __m256i h, int g, bool high) {
    __m256i v=_mm256_and_si256(nibble,_mm256_set1_epi8(15));
    if (high) {
        const __m256i bit=_mm256_set1_epi8((char)(1u<<g));
        const __m256i present=_mm256_cmpeq_epi8(_mm256_and_si256(h,bit),bit);
        v=_mm256_or_si256(v,_mm256_and_si256(present,_mm256_set1_epi8(16)));
    }
    return v;
}
NX_ROW_INLINE float nx_t_k45(const uint8_t * p, const float * a, float * dst, int n, bool high) {
    nx_weight_sum s=NX_WEIGHT_ZERO;
    for (int i=0;i<n;i+=256,p+=high?sizeof(block_q5_K):sizeof(block_q4_K)) {
        ggml_fp16_t xd,xm;memcpy(&xd,p,2);memcpy(&xm,p+2,2);
        const float d=GGML_CPU_FP16_TO_FP32(xd), m=GGML_CPU_FP16_TO_FP32(xm);
        const __m256i h=high?_mm256_loadu_si256((const __m256i *)(p+16)):_mm256_setzero_si256();
        const uint8_t * q=p+(high?48:16);
        // Consecutive groups share a packed byte stream and its bitplane.
        for (int g=0;g<8;g+=2) {
            int sc0,mi0,sc1,mi1;
            nx_t_scale(g,p+4,&sc0,&mi0);
            nx_t_scale(g+1,p+4,&sc1,&mi1);
            const __m256i packed=_mm256_loadu_si256((const __m256i *)(q+16*g));
            const __m256i lo=nx_t_affine_bits(packed,h,g,high);
            const __m256i hi=nx_t_affine_bits(_mm256_srli_epi16(packed,4),h,g+1,high);
            nx_t_sum32(&s,a,dst,i+32*g,0,lo,d*sc0,d*sc0,-m*mi0);
            nx_t_sum32(&s,a,dst,i+32*g+32,2,hi,d*sc1,d*sc1,-m*mi1);
        }
    }
    return dst?0:nx_w_reduce(&s);
}
NX_ROW_INLINE __m256i nx_t_six_bits(const block_q6_K * w, int g) {
    __m256i l=_mm256_loadu_si256((const __m256i *)(w->ql+(g/4)*64+(g&1)*32));
    __m256i h=_mm256_loadu_si256((const __m256i *)(w->qh+(g/4)*32));
    if (g&2) l=_mm256_srli_epi16(l,4);
    h=_mm256_srl_epi16(h,_mm_cvtsi32_si128(2*(g&3)));
    h=_mm256_slli_epi16(_mm256_and_si256(h,_mm256_set1_epi8(3)),4);
    __m256i code=_mm256_or_si256(_mm256_and_si256(l,_mm256_set1_epi8(15)),h);
    return _mm256_sub_epi8(code,_mm256_set1_epi8(32));
}
NX_ROW_INLINE float nx_t_k6(const block_q6_K * w, const float * a, float * dst, int n) {
    nx_weight_sum s=NX_WEIGHT_ZERO;
    for (int i=0;i<n;i+=256,++w) {
        const float d=GGML_CPU_FP16_TO_FP32(w->d);
        for (int g=0;g<8;g+=2) {
            nx_t_sum32(&s,a,dst,i+32*g,0,nx_t_six_bits(w,g),d*w->scales[2*g],d*w->scales[2*g+1],0);
            nx_t_sum32(&s,a,dst,i+32*g+32,2,nx_t_six_bits(w,g+1),d*w->scales[2*g+2],d*w->scales[2*g+3],0);
        }
    }
    return dst?0:nx_w_reduce(&s);
}
NX_ROW_INLINE bool nx_t_fused(enum ggml_type t, const uint8_t * p, const float * x, float * z, float * dst, int n) {
    if (n%GGML_F32_STEP) return false;
    float sum;
    switch (t) {
        case GGML_TYPE_Q4_0: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q4_0));break;
        case GGML_TYPE_Q4_1: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q4_1));break;
        case GGML_TYPE_Q5_0: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q5_0));break;
        case GGML_TYPE_Q5_1: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q5_1));break;
        case GGML_TYPE_Q8_0: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q8_0));break;
        case GGML_TYPE_Q4_K: sum=nx_t_k45(p,x,dst,n,false);break;
        case GGML_TYPE_Q5_K: sum=nx_t_k45(p,x,dst,n,true);break;
        case GGML_TYPE_Q6_K: sum=nx_t_k6((const block_q6_K *)p,x,dst,n);break;
        default:return false;
    }
    if (z) *z=sum;
    return true;
}

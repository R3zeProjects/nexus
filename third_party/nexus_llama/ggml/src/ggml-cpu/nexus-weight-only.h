// Weight-only CPU matrix products: never form an integer activation. A
// reference row uses the public ggml type decoder then the public F32 dot.
// The fast lane widens the original codes inside that same reduction tree.
#pragma once
#define NX_WEIGHT_MAX_K 16384

static bool nx_weight_is_encoded(enum ggml_type t) {
    return ggml_is_quantized(t) || t==GGML_TYPE_BF16;
}
static bool nx_weight_supported(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_BF16: return true;
        default: return false;
    }
}
// Refuse a new graph rather than falling through to a Q8 conversion or
// silently dispatching packed weights through an extra CPU buffer.
static bool nx_weight_graph_ok(const struct ggml_cgraph * g, uint64_t * dense, uint64_t * routed, bool views) {
    for (int i=0;i<g->n_nodes;i++) {
        const struct ggml_tensor * t=g->nodes[i];
        // Earlier prefill microbatches can have no requested logits;
        // zero-element products are never executed by ggml_compute_forward.
        if (ggml_op_is_empty(t->op) || ggml_is_empty(t) || !(t->flags&GGML_TENSOR_FLAG_COMPUTE)) continue;
        if (nx_weight_is_encoded(t->type)) return false;
        const struct ggml_tensor * w=t->src[0], * x=t->src[1];
        const bool id=t->op==GGML_OP_MUL_MAT_ID;
        if (!id && t->op!=GGML_OP_MUL_MAT) continue;
        if (!w || !x || nx_weight_is_encoded(x->type)) return false;
        if (!nx_weight_is_encoded(w->type)) {
            if (id && views) return false; // never bypass the explicitly bounded path
            continue;
        }
        if (id) ++*routed; else ++*dense;
        if (!nx_weight_supported(w->type) || !ggml_get_type_traits(w->type)->to_float ||
            w->ne[0]<=0 || w->ne[0]>NX_WEIGHT_MAX_K || w->ne[0]!=x->ne[0] ||
            w->ne[0]%ggml_blck_size(w->type) || w->nb[0]!=ggml_type_size(w->type) ||
            x->type!=GGML_TYPE_F32 || x->nb[0]!=sizeof(float) || t->type!=GGML_TYPE_F32 ||
            t->nb[0]!=sizeof(float) || t->ne[0]!=w->ne[1] || t->ne[0]<=0 ||
            ggml_nelements(t)>INT32_MAX-NX_TRACE_THREADS || ggml_get_op_params_i32(t,1)==GGML_HINT_SRC0_IS_HADAMARD)
            return false;
        if (id) {
            const struct ggml_tensor * ids=t->src[2];
            if (t->src[4] || !ids || ids->type!=GGML_TYPE_I32 || w->ne[3]!=1 || x->ne[3]!=1 ||
                t->ne[3]!=1 || ids->ne[0]!=t->ne[1] || ids->ne[1]!=t->ne[2] ||
                x->ne[2]!=t->ne[2] || x->ne[1]<1 || w->ne[2]<1) return false;
        } else if (t->src[3] || t->ne[1]!=x->ne[1] || t->ne[2]!=x->ne[2] || t->ne[3]!=x->ne[3] ||
                   w->ne[2]<1 || w->ne[3]<1 || x->ne[2]%w->ne[2] || x->ne[3]%w->ne[3]) {
            return false;
        }
    }
    return true;
}

#if defined(__AVX2__) && defined(__FMA__) && (defined(GGML_F32_STEP) && (GGML_F32_STEP==32 || GGML_F32_STEP==64))
#define NX_WEIGHT_SIMD 1
typedef struct { GGML_F32_VEC lane[4]; } nx_weight_sum;
static inline __m256i nx_w_nibbles(const uint8_t * q) {
    const __m128i a=_mm_loadu_si128((const __m128i *)q);
    return _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(a),_mm_srli_epi16(a,4),1),
                            _mm256_set1_epi8(15));
}
static inline __m256i nx_w_bitplane(const uint8_t * high) {
    uint32_t mask;
    memcpy(&mask,high,4);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    return _mm256_maskz_set1_epi8(mask,16);
#else
    const __m256i bytes=_mm256_shuffle_epi8(_mm256_set1_epi32((int)mask),_mm256_set_epi64x(
        0x0303030303030303LL,0x0202020202020202LL,0x0101010101010101LL,0));
    const __m256i bits=_mm256_set1_epi64x((int64_t)UINT64_C(0x8040201008040201));
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bytes,bits),bits),_mm256_set1_epi8(16));
#endif
}
// Read exactly the stored codes. The half scales times the small integer
// factors fit F32; keep the affine offset separate from the activation FMA.
// With a non-null dst, expand once into the existing row scratch for prefill.
// Otherwise dispatch constant lane pairs, avoiding indexed accumulator spills.
#if defined(_MSC_VER)
#define NX_ROW_INLINE static __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define NX_ROW_INLINE static inline __attribute__((always_inline))
#else
#define NX_ROW_INLINE static inline
#endif
#define NX_WEIGHT_ZERO {{GGML_F32_VEC_ZERO,GGML_F32_VEC_ZERO,GGML_F32_VEC_ZERO,GGML_F32_VEC_ZERO}}
NX_ROW_INLINE void nx_w_sum32(nx_weight_sum * s, const float * a, float * dst, int base, int lane,
                              __m256i code, GGML_F32_VEC d0, GGML_F32_VEC d1, GGML_F32_VEC shift, bool biased) {
#if GGML_F32_STEP==64
    const __m512 v0=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(code)));
    const __m512 v1=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(code,1)));
    const __m512 x0=biased?_mm512_fmadd_ps(v0,d0,shift):_mm512_mul_ps(v0,d0);
    const __m512 x1=biased?_mm512_fmadd_ps(v1,d1,shift):_mm512_mul_ps(v1,d1);
    if (dst) {
        _mm512_storeu_ps(dst+base,x0);
        _mm512_storeu_ps(dst+base+16,x1);
    } else {
        s->lane[lane]=_mm512_fmadd_ps(x0,_mm512_loadu_ps(a+base),s->lane[lane]);
        s->lane[lane+1]=_mm512_fmadd_ps(x1,_mm512_loadu_ps(a+base+16),s->lane[lane+1]);
    }
#else
    (void)lane;
    const __m128i lo=_mm256_castsi256_si128(code), hi=_mm256_extracti128_si256(code,1);
#define NX_F32_PART(i,src,d) do { \
    const __m256 v=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(src)); \
    const __m256 f=biased?_mm256_fmadd_ps(v,d,shift):_mm256_mul_ps(v,d); \
    if (dst) _mm256_storeu_ps(dst+base+8*(i),f); \
    else s->lane[i]=_mm256_fmadd_ps(f,_mm256_loadu_ps(a+base+8*(i)),s->lane[i]); \
} while(0)
    NX_F32_PART(0,lo,d0); NX_F32_PART(1,_mm_srli_si128(lo,8),d0);
    NX_F32_PART(2,hi,d1); NX_F32_PART(3,_mm_srli_si128(hi,8),d1);
#undef NX_F32_PART
#endif
}
NX_ROW_INLINE float nx_w_reduce(nx_weight_sum * s) {
    float val;
    GGML_F32_VEC_REDUCE(val,s->lane);
    return val;
}
NX_ROW_INLINE void nx_w_small32(nx_weight_sum * s, const uint8_t * p, const float * a, float * dst,
                               int offset, int lane, int type) {
    const bool biased=type==GGML_TYPE_Q4_1 || type==GGML_TYPE_Q5_1;
    const bool five=type==GGML_TYPE_Q5_0 || type==GGML_TYPE_Q5_1;
    ggml_fp16_t d,m;
    memcpy(&d,p,2);
    float b=0;
    if (biased) { memcpy(&m,p+2,2); b=GGML_CPU_FP16_TO_FP32(m); }
    const float scale=GGML_CPU_FP16_TO_FP32(d);
    __m256i q;
    if (type==GGML_TYPE_Q8_0) q=_mm256_loadu_si256((const __m256i *)(p+2));
    else {
        const uint8_t * raw=p+(biased?4:2);
        q=nx_w_nibbles(raw+(five?4:0));
        if (five) q=_mm256_or_si256(q,nx_w_bitplane(raw));
        if (!biased) q=_mm256_sub_epi8(q,_mm256_set1_epi8(five?16:8));
    }
    nx_w_sum32(s,a,dst,offset,lane,q,GGML_F32_VEC_SET1(scale),GGML_F32_VEC_SET1(scale),GGML_F32_VEC_SET1(b),true);
}
NX_ROW_INLINE float nx_w_small(const uint8_t * p, const float * a, float * dst, int n, int type, int bs) {
    nx_weight_sum s=NX_WEIGHT_ZERO;
    for (int i=0;i<n;i+=GGML_F32_STEP,p+=bs*(GGML_F32_STEP/32)) {
        nx_w_small32(&s,p,a,dst,i,0,type);
#if GGML_F32_STEP==64
        nx_w_small32(&s,p+bs,a,dst,i+32,2,type);
#endif
    }
    return dst?0:nx_w_reduce(&s);
}

// Factor the 256-element block into diagonal coefficients and a small
// code matrix, keeping the diagonal on the weight side of *each* F32 FMA.
// Moving it across dot(Q,X) would change rounding near ties.
#if GGML_F32_STEP==64
#define NX_COEF4(c) _mm512_broadcast_f32x4(c)
#define NX_PICK(c,k) _mm512_permute_ps(c,(k)*0x55)
#else
#define NX_COEF4(c) _mm256_insertf128_ps(_mm256_castps128_ps256(c),c,1)
#define NX_PICK(c,k) _mm256_permute_ps(c,(k)*0x55)
#endif
NX_ROW_INLINE __m128 nx_w_four(uint32_t x, float d) {
    return _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)x))),_mm_set1_ps(d));
}
NX_ROW_INLINE __m256i nx_w_affine_bits(__m256i nibble, __m256i h, int g, bool high) {
    const __m256i v=_mm256_and_si256(nibble,_mm256_set1_epi8(15));
    if (!high) return v;
    // Keep only bit 4 of each byte. No bit crosses a byte boundary at
    // that position for g=0..7, even though the shifts are on words.
    const __m256i aligned=g<4?_mm256_slli_epi16(h,4-g):_mm256_srli_epi16(h,g-4);
    return _mm256_or_si256(v,_mm256_and_si256(aligned,_mm256_set1_epi8(16)));
}
NX_ROW_INLINE float nx_w_k45(const uint8_t * p, const float * a, float * dst, int n, bool high) {
    nx_weight_sum s=NX_WEIGHT_ZERO;
    for (int i=0;i<n;i+=256,p+=high?sizeof(block_q5_K):sizeof(block_q4_K)) {
        ggml_fp16_t xd,xm;memcpy(&xd,p,2);memcpy(&xm,p+2,2);
        const float d=GGML_CPU_FP16_TO_FP32(xd),m=-GGML_CPU_FP16_TO_FP32(xm);
        const __m256i h=high?_mm256_loadu_si256((const __m256i *)(p+16)):_mm256_setzero_si256();
        const uint8_t * q=p+(high?48:16);
        uint32_t x,y,z;
        memcpy(&x,p+4,4); memcpy(&y,p+8,4); memcpy(&z,p+12,4);
        // Four independent byte lanes per packed word: scale and bias in
        // four 4x1 vectors instead of 16 scalar extractions/conversions.
        const uint32_t keep=0x3f3f3f3fU, top=0x30303030U, low=0x0f0f0f0fU;
#define NX_K_PAIR(g,j) do { \
    const __m256i packed=_mm256_loadu_si256((const __m256i *)(q+16*(g))); \
    const __m256i lo=nx_w_affine_bits(packed,h,g,high); \
    const __m256i hi=nx_w_affine_bits(_mm256_srli_epi16(packed,4),h,(g)+1,high); \
    const GGML_F32_VEC d0=NX_PICK(sc,j),d1=NX_PICK(sc,(j)+1); \
    nx_w_sum32(&s,a,dst,i+32*(g),0,lo,d0,d0,NX_PICK(mi,j),true); \
    nx_w_sum32(&s,a,dst,i+32*(g)+32,2,hi,d1,d1,NX_PICK(mi,(j)+1),true); \
} while(0)
        {
            const GGML_F32_VEC sc=NX_COEF4(nx_w_four(x&keep,d)), mi=NX_COEF4(nx_w_four(y&keep,m));
            NX_K_PAIR(0,0); NX_K_PAIR(2,2);
        }
        {
            const GGML_F32_VEC sc=NX_COEF4(nx_w_four(((x>>2)&top)|(z&low),d));
            const GGML_F32_VEC mi=NX_COEF4(nx_w_four(((y>>2)&top)|((z>>4)&low),m));
            NX_K_PAIR(4,0); NX_K_PAIR(6,2);
        }
#undef NX_K_PAIR
    }
    return dst?0:nx_w_reduce(&s);
}

NX_ROW_INLINE __m256i nx_w_six_bits(__m256i l, __m256i h, int g) {
    if (g&2) l=_mm256_srli_epi16(l,4);
    h=g<2?_mm256_slli_epi16(h,4-2*g):_mm256_srli_epi16(h,2*g-4);
    __m256i code=_mm256_or_si256(_mm256_and_si256(l,_mm256_set1_epi8(15)),_mm256_and_si256(h,_mm256_set1_epi8(48)));
    return _mm256_sub_epi8(code,_mm256_set1_epi8(32));
}
NX_ROW_INLINE float nx_w_k6(const block_q6_K * w, const float * a, float * dst, int n) {
    nx_weight_sum s=NX_WEIGHT_ZERO;
    for (int i=0;i<n;i+=256,++w) {
        const __m128 d=_mm_set1_ps(GGML_CPU_FP16_TO_FP32(w->d));
        for (int part=0;part<2;++part) {
            const int pos=i+128*part;
            const __m256i l0=_mm256_loadu_si256((const __m256i *)(w->ql+64*part));
            const __m256i l1=_mm256_loadu_si256((const __m256i *)(w->ql+64*part+32));
            const __m256i h=_mm256_loadu_si256((const __m256i *)(w->qh+32*part));
            const __m128i meta=_mm_loadl_epi64((const __m128i *)(w->scales+8*part));
            // One common d times the signed scale vector; Q6_K has no bias.
            const GGML_F32_VEC c0=NX_COEF4(_mm_mul_ps(d,_mm_cvtepi32_ps(_mm_cvtepi8_epi32(meta))));
            const GGML_F32_VEC c1=NX_COEF4(_mm_mul_ps(d,_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(meta,4)))));
#define NX_SIX(g,l,c,j) nx_w_sum32(&s,a,dst,pos+32*(g),((g)&1)*2,nx_w_six_bits(l,h,g), \
                                      NX_PICK(c,j),NX_PICK(c,(j)+1),GGML_F32_VEC_ZERO,false)
            NX_SIX(0,l0,c0,0); NX_SIX(1,l1,c0,2);
            NX_SIX(2,l0,c1,0); NX_SIX(3,l1,c1,2);
#undef NX_SIX
        }
    }
    return dst?0:nx_w_reduce(&s);
}
#undef NX_COEF4
#undef NX_PICK
NX_ROW_INLINE bool nx_w_fused(enum ggml_type t, const uint8_t * p, const float * x, float * z, float * dst, int n) {
    if (n%GGML_F32_STEP) return false;
    float sum;
    switch (t) {
        case GGML_TYPE_Q4_0: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q4_0));break;
        case GGML_TYPE_Q4_1: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q4_1));break;
        case GGML_TYPE_Q5_0: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q5_0));break;
        case GGML_TYPE_Q5_1: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q5_1));break;
        case GGML_TYPE_Q8_0: sum=nx_w_small(p,x,dst,n,t,sizeof(block_q8_0));break;
        case GGML_TYPE_Q4_K: sum=nx_w_k45(p,x,dst,n,false);break;
        case GGML_TYPE_Q5_K: sum=nx_w_k45(p,x,dst,n,true);break;
        case GGML_TYPE_Q6_K: sum=nx_w_k6((const block_q6_K *)p,x,dst,n);break;
        default:return false;
    }
    if (z) *z=sum;
    return true;
}

// Keep the two register-heavy reduction loops out of the same stack frame.
// Live prompt accumulators must not cause spills in single-column decode.
#if defined(_MSC_VER)
#define NX_FACTOR_FN static __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define NX_FACTOR_FN static __attribute__((noinline))
#else
#define NX_FACTOR_FN static
#endif
#if GGML_F32_STEP==32 && !defined(NEXUS_FACTOR_DECODE)
#define NX_FACTOR_LEGACY_DECODE 1
#include "nexus-tiles-dot.h"
NX_ROW_INLINE bool nx_w_dot(enum ggml_type t, const uint8_t * p, const float * x, float * z, int n) {
    return nx_t_fused(t,p,x,z,NULL,n);
}
#else
NX_FACTOR_FN bool nx_w_dot(enum ggml_type t, const uint8_t * p, const float * x, float * z, int n) {
    return nx_w_fused(t,p,x,z,NULL,n);
}
#endif

// The same four F32 chains per output as ggml_vec_dot_f32. One expanded
// weight-vector load is shared by four token columns (two on AVX2). Never
// reassociate across columns, pack input activations or read a padded tail.
#if GGML_F32_STEP==64
static void nx_w_apply_columns(const float * weights, const uint8_t * xp, size_t in_stride,
                               uint8_t * out, size_t out_stride, int n, int64_t cols) {
#if GGML_F32_STEP==64
    const int width=4;
#else
    const int width=2;
#endif
    int64_t col=0;
    for (;col+width<=cols;col+=width) {
        nx_weight_sum s0=NX_WEIGHT_ZERO,s1=NX_WEIGHT_ZERO;
        const float * a0=(const float *)(xp+col*in_stride);
        const float * a1=(const float *)(xp+(col+1)*in_stride);
#if GGML_F32_STEP==64
        nx_weight_sum s2=NX_WEIGHT_ZERO,s3=NX_WEIGHT_ZERO;
        const float * a2=(const float *)(xp+(col+2)*in_stride);
        const float * a3=(const float *)(xp+(col+3)*in_stride);
#endif
        for (int i=0;i<n;i+=GGML_F32_STEP) {
#define NX_COL_STEP(k) do { \
    const int off=i+(k)*GGML_F32_EPR; \
    const GGML_F32_VEC qv=GGML_F32_VEC_LOAD(weights+off); \
    NX_COL_ADD(0,k) NX_COL_ADD(1,k) NX_COL_UPPER(k) \
} while(0)
#define NX_COL_ADD(j,k) s##j.lane[k]=GGML_F32_VEC_FMA(s##j.lane[k],qv,GGML_F32_VEC_LOAD(a##j+off));
#if GGML_F32_STEP==64
#define NX_COL_UPPER(k) NX_COL_ADD(2,k) NX_COL_ADD(3,k)
#else
#define NX_COL_UPPER(k)
#endif
            NX_COL_STEP(0); NX_COL_STEP(1); NX_COL_STEP(2); NX_COL_STEP(3);
#undef NX_COL_UPPER
#undef NX_COL_ADD
#undef NX_COL_STEP
        }
        *(float *)(out+col*out_stride)=nx_w_reduce(&s0);
        *(float *)(out+(col+1)*out_stride)=nx_w_reduce(&s1);
#if GGML_F32_STEP==64
        *(float *)(out+(col+2)*out_stride)=nx_w_reduce(&s2);
        *(float *)(out+(col+3)*out_stride)=nx_w_reduce(&s3);
#endif
    }
    for (;col<cols;col++)
        ggml_vec_dot_f32(n,(float *)(out+col*out_stride),0,weights,0,(const float *)(xp+col*in_stride),0,1);
}
#endif
// Factor the dense prompt product over complete rectangles. Each output
// keeps its original four F32 chains, including at the short column tail.
// No split-K reduction, no activation conversion and no new scratch.
#if GGML_F32_STEP==64
#define NX_RECT_PAIRS 1
#endif

NX_FACTOR_FN int64_t nx_w_rect_columns(const float * weights, const uint8_t * xp, size_t in_stride,
                                 uint8_t * out, size_t out_stride, int n, int64_t cols) {
    int64_t col=0;
    for (;col+3<=cols;col+=3) {
        nx_weight_sum s0=NX_WEIGHT_ZERO,s1=NX_WEIGHT_ZERO,s2=NX_WEIGHT_ZERO;
#if defined(NX_RECT_PAIRS)
        nx_weight_sum t0=NX_WEIGHT_ZERO,t1=NX_WEIGHT_ZERO,t2=NX_WEIGHT_ZERO;
#endif
        const float * a0=(const float *)(xp+col*in_stride);
        const float * a1=(const float *)(xp+(col+1)*in_stride);
        const float * a2=(const float *)(xp+(col+2)*in_stride);
        for (int i=0;i<n;i+=GGML_F32_STEP) {
#if defined(NX_RECT_PAIRS)
#define NX_RECT_LOAD const GGML_F32_VEC w1=GGML_F32_VEC_LOAD(weights+n+off);
#define NX_RECT_SECOND(j,k) t##j.lane[k]=GGML_F32_VEC_FMA(t##j.lane[k],w1,xv);
#else
#define NX_RECT_LOAD
#define NX_RECT_SECOND(j,k)
#endif
#define NX_RECT_COL(j,k) do { \
    const GGML_F32_VEC xv=GGML_F32_VEC_LOAD(a##j+off); \
    s##j.lane[k]=GGML_F32_VEC_FMA(s##j.lane[k],w0,xv); \
    NX_RECT_SECOND(j,k) \
} while(0)
#define NX_RECT_STEP(k) do { \
    const int off=i+(k)*GGML_F32_EPR; \
    const GGML_F32_VEC w0=GGML_F32_VEC_LOAD(weights+off); \
    NX_RECT_LOAD \
    NX_RECT_COL(0,k); NX_RECT_COL(1,k); NX_RECT_COL(2,k); \
} while(0)
            NX_RECT_STEP(0); NX_RECT_STEP(1); NX_RECT_STEP(2); NX_RECT_STEP(3);
#undef NX_RECT_STEP
#undef NX_RECT_COL
#undef NX_RECT_SECOND
#undef NX_RECT_LOAD
        }
        *(float *)(out+col*out_stride)=nx_w_reduce(&s0);
        *(float *)(out+(col+1)*out_stride)=nx_w_reduce(&s1);
        *(float *)(out+(col+2)*out_stride)=nx_w_reduce(&s2);
#if defined(NX_RECT_PAIRS)
        ((float *)(out+col*out_stride))[1]=nx_w_reduce(&t0);
        ((float *)(out+(col+1)*out_stride))[1]=nx_w_reduce(&t1);
        ((float *)(out+(col+2)*out_stride))[1]=nx_w_reduce(&t2);
#endif
    }
    return col;
}
static void nx_w_column_tail(const float * weights, const uint8_t * xp, size_t in_stride,
                               uint8_t * out, size_t out_stride, int n, int64_t cols) {
    const int width=2;
    int64_t col=0;
    for (;col+width<=cols;col+=width) {
        nx_weight_sum s0=NX_WEIGHT_ZERO,s1=NX_WEIGHT_ZERO;
        const float * a0=(const float *)(xp+col*in_stride);
        const float * a1=(const float *)(xp+(col+1)*in_stride);
        for (int i=0;i<n;i+=GGML_F32_STEP) {
#define NX_COL_STEP(k) do { \
    const int off=i+(k)*GGML_F32_EPR; \
    const GGML_F32_VEC qv=GGML_F32_VEC_LOAD(weights+off); \
    NX_COL_ADD(0,k) NX_COL_ADD(1,k) NX_COL_UPPER(k) \
} while(0)
#define NX_COL_ADD(j,k) s##j.lane[k]=GGML_F32_VEC_FMA(s##j.lane[k],qv,GGML_F32_VEC_LOAD(a##j+off));
#define NX_COL_UPPER(k)
            NX_COL_STEP(0); NX_COL_STEP(1); NX_COL_STEP(2); NX_COL_STEP(3);
#undef NX_COL_UPPER
#undef NX_COL_ADD
#undef NX_COL_STEP
        }
        *(float *)(out+col*out_stride)=nx_w_reduce(&s0);
        *(float *)(out+(col+1)*out_stride)=nx_w_reduce(&s1);
    }
    for (;col<cols;col++)
        ggml_vec_dot_f32(n,(float *)(out+col*out_stride),0,weights,0,(const float *)(xp+col*in_stride),0,1);
}
#include "nexus-route.h"
#include "nexus-dense-pair.h"
#undef NX_FACTOR_FN
#undef NX_WEIGHT_ZERO
#undef NX_ROW_INLINE
#endif

// Input and expanded-weight operand counts implied by this exact loop
// schedule, compared to the prior 1x4 (AVX-512) / 1x2 (AVX2) rectangle.
// Not cache misses, RAM traffic, or a count of the routed expert path.
#if defined(NX_WEIGHT_SIMD)
static void nx_factor_dense(nx_factor_stats_v1 * c, enum ggml_type type, uint64_t n,
                            uint64_t rows, uint64_t slices, uint64_t cols) {
    if (type==GGML_TYPE_BF16 || n%GGML_F32_STEP) return;
    const uint64_t m=rows*slices;
    const uint64_t blocks=m*(n/256);
    if (type==GGML_TYPE_Q5_K) c->q5_blocks+=blocks;
    if (type==GGML_TYPE_Q6_K) c->q6_blocks+=blocks;
    if (type==GGML_TYPE_Q4_K) c->q4_blocks+=blocks;
    if (cols==1) return;
#if defined(NX_RECT_PAIRS)
    const uint64_t width=4;
    const uint64_t rect=n<=NX_WEIGHT_MAX_K/2 && cols>=3 ? (rows/2)*2*slices:0;
    const uint64_t input_saved=(rect/2)*(cols/3)*3;
#else
    const uint64_t width=2;
    const uint64_t rect=cols>=3?m:0;
    const uint64_t input_saved=0;
#endif
    const uint64_t old_loads=cols/width+cols%width;
    c->prefill_rows+=m;
    c->rectangle_rows+=rect;
    c->shared_dot_count+=rect*(cols/3)*3;
    c->prior_input+=m*cols*n;
    c->current_input+=(m*cols-input_saved)*n;
    c->prior_weights+=m*old_loads*n;
    c->current_weights+=((m-rect)*old_loads+rect*((cols+2)/3))*n;
}
#endif

// Both prefill and decode. A complete row is widened once for each prefill
// column group. The optional fast lane streams decode blocks into FP32
// accumulators, without storing the row. For routed ops only selected expert
// slices are read. A -1 router entry remains a zero output column.
#include "nexus-residual.h"
static void nx_weight_product(const struct ggml_compute_params * p, struct ggml_tensor * t, int node_n) {
    const struct ggml_tensor * w=t->src[0], * x=t->src[1], * ids=t->src[2];
    const bool routed=t->op==GGML_OP_MUL_MAT_ID;
    struct ggml_threadpool * tp=p->threadpool;
    const int n=(int)w->ne[0];
    const int64_t cols=routed ? 1 : x->ne[1];
    const struct ggml_tensor * gate=tp->nexus_residual ? nx_residual_gate(tp->cgraph, node_n) : NULL;
    nx_residual_lane_v1 cost={0};
    const int64_t slices=routed ? ids->ne[0]*ids->ne[1] : x->ne[2]*x->ne[3];
    // Contiguous bands for dense GEMV only. Keep at least eight jobs per
    // worker on large matrices and retain the original grain on small ones.
    // Products with varying row costs (experts, gates) remain untouched.
    const bool bands=tp->nexus_bands && !routed && !gate && cols==1 && slices==1 &&
        (w->type==GGML_TYPE_Q4_K || w->type==GGML_TYPE_Q5_1 || w->type==GGML_TYPE_Q8_0 ||
         w->type==GGML_TYPE_Q5_K || w->type==GGML_TYPE_Q6_K);
    const int64_t tile=bands ? 16*MIN(8, MAX(1,w->ne[1]/(128*p->nth))) : 16;
    const int64_t tiles=(w->ne[1]+tile-1)/tile;
    float scratch[NX_WEIGHT_MAX_K];
    ggml_to_float_t expand=ggml_get_type_traits(w->type)->to_float;
#if defined(NX_WEIGHT_SIMD)
    nx_dag_plan * plan=!gate && routed && tp->nexus_weights==2?nx_dag_workspace(p,w,ids,n):NULL;
#endif
#if defined(NX_RECT_PAIRS)
    const bool paired=!gate && tp->nexus_weights==2 && !routed && cols==1 && n%64==0 &&
            (w->type==GGML_TYPE_Q5_1 || w->type==GGML_TYPE_Q8_0);
#endif
    if (p->ith==0) {
        ++tp->nexus_weight_stats->calls;
        if (bands) {
            ++tp->nexus_bands->products;
            tp->nexus_bands->rows+=w->ne[1];
            tp->nexus_bands->jobs+=tiles;
            tp->nexus_bands->legacy_jobs+=(w->ne[1]+15)/16;
#if defined(NX_RECT_PAIRS)
            if (paired) tp->nexus_bands->direct_pair_rows+=(w->ne[1]/2)*2;
#endif
        }
#if defined(NX_RECT_PAIRS)
        if (paired && tp->nexus_dag) {
            const uint64_t rows=(w->ne[1]/2)*2*slices;
            tp->nexus_dag->pair_dot_rows+=rows;
            tp->nexus_dag->pair_avoided_input_bytes+=(rows/2)*n*4;
        }
#endif
#if defined(NX_WEIGHT_SIMD)
        if (plan) nx_dag_prepare(p,t,plan,n);
        if (!routed && !gate && tp->nexus_factors)
            nx_factor_dense(tp->nexus_factors,w->type,n,w->ne[1],slices,cols);
#endif
        if (routed) {
            ++tp->nexus_weight_stats->routed;
            if (tp->nexus_view_lookup) {
                tp->nexus_views=tp->nexus_view_lookup(tp->nexus_view_context,w,ids);
                if (!tp->nexus_views) atomic_store_explicit(&tp->nexus_route_error,1,memory_order_relaxed);
            }
        } else if (tp->nexus_dense_lookup) {
            tp->nexus_dense_view=tp->nexus_dense_lookup(tp->nexus_dense_context,w);
            if (!tp->nexus_dense_view) atomic_store_explicit(&tp->nexus_route_error,1,memory_order_relaxed);
        }
        atomic_store_explicit(&tp->current_chunk,p->nth,memory_order_relaxed);
    }
    if (p->nth>1) ggml_barrier(tp);
    if (routed && tp->nexus_view_lookup && !tp->nexus_views) return;
    if (!routed && tp->nexus_dense_lookup && !tp->nexus_dense_view) return;
#if defined(NX_WEIGHT_SIMD)
    if (plan && plan->jobs) {
        nx_dag_execute(p,t,plan,scratch);
        return;
    }
#endif
    int64_t fast=0,slow=0,expanded=0,shared_cols=0;
    for (int64_t job=p->ith;job<tiles*slices;job=atomic_fetch_add_explicit(&tp->current_chunk,1,memory_order_relaxed)) {
        const int64_t group=job/tiles, first=(job%tiles)*tile, end=MIN(first+tile,w->ne[1]);
        const uint8_t * wp=(!routed && tp->nexus_dense_lookup) ? tp->nexus_dense_view : (const uint8_t *)w->data;
        const uint8_t * xp=(const uint8_t *)x->data;
        uint8_t * op=(uint8_t *)t->data;
        if (routed) {
            const int64_t k=group%ids->ne[0], token=group/ids->ne[0];
            int32_t id;
            memcpy(&id,(const uint8_t *)ids->data+k*ids->nb[0]+token*ids->nb[1],sizeof(id));
            op+=k*t->nb[1]+token*t->nb[2];
            if (id<0 || id>=w->ne[2]) {
                if (id!=-1) atomic_store_explicit(&tp->nexus_route_error,1,memory_order_relaxed);
                memset((float *)op+first,0,(size_t)(end-first)*sizeof(float));
                continue;
            }
            wp=tp->nexus_views?tp->nexus_views[id]:wp+(size_t)id*w->nb[2];
            xp+=(k%x->ne[1])*x->nb[1]+token*x->nb[2];
        } else {
            const int64_t h=group%x->ne[2], batch=group/x->ne[2];
            wp+=h/(x->ne[2]/w->ne[2])*w->nb[2]+batch/(x->ne[3]/w->ne[3])*w->nb[3];
            xp+=h*x->nb[2]+batch*x->nb[3];
            op+=h*t->nb[2]+batch*t->nb[3];
        }
#if defined(NX_RECT_PAIRS)
        const int64_t pair_end=cols>=3 && n<=NX_WEIGHT_MAX_K/2 ? first+((end-first)&~(int64_t)1):first;
#else
        const int64_t pair_end=first;
        (void)pair_end;
#endif
        if (gate) {
            // Gate is already complete and live through its unique SwiGLU
            // consumer. For a routed product this slice is one (expert,token).
            const uint8_t * gp=(const uint8_t *)gate->data +
                (routed ? (group%ids->ne[0])*gate->nb[1]+(group/ids->ne[0])*gate->nb[2] : 0);
            for (int64_t row=first;row<end;row++) {
                const uint8_t * block=wp+row*w->nb[1];
                bool loaded=false;
                for (int64_t col=0;col<cols;col++) {
                    const float g=((const float *)(gp+col*gate->nb[1]))[row];
                    const int action=nx_residual_action(g,tp->nexus_residual);
                    float * dst=(float *)(op+col*t->nb[1])+row;
                    ++cost.eligible;
                    if (!action) { *dst=0.0f; ++cost.skipped; continue; }
                    if (action==2) ++cost.restored;
                    const float * vec=(const float *)(xp+col*x->nb[1]);
                    if (!loaded) {
                        loaded=true;
#if defined(NX_WEIGHT_SIMD)
                        if (cols==1 && nx_w_dot(w->type,block,vec,dst,n)) { ++fast; continue; }
                        if (cols>1 && nx_w_fused(w->type,block,NULL,NULL,scratch,n)) { ++fast; ++expanded; }
                        else
#endif
                        { expand(block,scratch,n); ++slow; }
                    }
                    ggml_vec_dot_f32(n,dst,0,scratch,0,vec,0,1);
                }
                if (!loaded) { ++cost.zero_rows; cost.cold_bytes+=w->nb[1]; }
            }
            if (tiles*slices<=p->nth) break;
            continue;
        }
        int64_t next_row=first;
#if defined(NX_RECT_PAIRS)
        if (paired && first+1<end) {
            const int paired_rows=(int)((end-first)/2)*2;
            if (bands)
                nx_band_pair_rows(wp+first*w->nb[1],w->nb[1],(const float *)xp,(float *)op+first,
                                 n,paired_rows,w->type==GGML_TYPE_Q5_1);
            else nx_pair_rows(wp+first*w->nb[1],w->nb[1],(const float *)xp,(float *)op+first,
                              n,paired_rows,w->type==GGML_TYPE_Q5_1);
            next_row+=paired_rows;
            fast+=paired_rows;
        }
#endif
        for (int64_t row=next_row;row<end;row++) {
            const uint8_t * block=wp+row*w->nb[1];
#if defined(NX_WEIGHT_SIMD)
            if (tp->nexus_weights==2 && cols==1) {
                if (row+2<end) _mm_prefetch((const char *)(block+2*w->nb[1]),_MM_HINT_T0);
                if (nx_w_dot(w->type,block,(const float *)xp,(float *)op+row,n)) {++fast; continue;}
            } else if (tp->nexus_weights==2 && cols>1) {
                const bool pair=row<pair_end;
                const int second=pair && (row&1);
                if (nx_w_fused(w->type,block,NULL,NULL,scratch+n*second,n)) {
                    ++fast; ++expanded;
                    if (pair && !second) continue;
                    uint8_t * out=op+(row-second)*sizeof(float);
#if defined(NX_RECT_PAIRS)
                    if (!pair) {
                        nx_w_apply_columns(scratch,xp,x->nb[1],out,t->nb[1],n,cols);
                        shared_cols+=cols-cols%4;
                        continue;
                    }
#endif
                    const int64_t done=nx_w_rect_columns(scratch,xp,x->nb[1],out,t->nb[1],n,cols);
                    const int64_t tail=cols-done;
                    shared_cols+=(done+(tail==2?2:0))*(1+second);
                    if (tail) {
                        for (int r=0;r<=second;++r)
                            nx_w_column_tail(scratch+n*r,xp+done*x->nb[1],x->nb[1],
                                             out+done*t->nb[1]+r*sizeof(float),t->nb[1],n,tail);
                    }
                    continue;
                }
            }
#endif
            expand(block,scratch,n);
            ++slow;
            for (int64_t col=0;col<cols;col++) {
                ggml_vec_dot_f32(n,(float *)(op+col*t->nb[1])+row,0,
                                    scratch,0,(const float *)(xp+col*x->nb[1]),0,1);
            }
        }
        if (tiles*slices<=p->nth) break;
    }
    if (p->ith<NX_TRACE_THREADS) {
        if (gate) {
            nx_residual_lane_v1 * lane=&tp->nexus_residual_stats->lane[p->ith];
            lane->eligible+=cost.eligible; lane->skipped+=cost.skipped; lane->restored+=cost.restored;
            lane->eligible_elements+=cost.eligible*n;
            lane->skipped_elements+=cost.skipped*n;
            lane->restored_elements+=cost.restored*n;
            lane->zero_rows+=cost.zero_rows; lane->cold_bytes+=cost.cold_bytes;
        }
        tp->nexus_weight_stats->lane[p->ith].fast+=fast;
        tp->nexus_weight_stats->lane[p->ith].slow+=slow;
        tp->nexus_weight_stats->lane[p->ith].expanded+=expanded;
        tp->nexus_weight_stats->lane[p->ith].shared_cols+=shared_cols;
        if (routed) {
            tp->nexus_weight_stats->lane[p->ith].fast_routed+=fast;
            tp->nexus_weight_stats->lane[p->ith].slow_routed+=slow;
        }
    }
}

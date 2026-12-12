// Load each F32 activation vector once for multiple F16 weight rows.
// The four dependency chains and final reduction match ggml_vec_dot_f16_f32
// on each ISA. No weight prepack, narrow activations, LUT or KV changes.
// Input is restricted to widths divisible by 64: scalar tails stay in ggml.
#pragma once
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__F16C__) && defined(__FMA__))
#include <immintrin.h>
#define NX_FP_LANES 1
#if defined(__AVX512F__)
typedef __m512 nx_fp_vec;
#define NX_FP_ROWS 4
#define NX_FP_WIDTH 16
#define NX_FP_FROM(p) _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(p)))
#define NX_FP_ZERO() _mm512_setzero_ps()
#define NX_FP_FMA(w,x,a) _mm512_fmadd_ps(w,x,a)
#define NX_FP_LOAD(p) _mm512_loadu_ps(p)
#define NX_FP_ADD(a,b) _mm512_add_ps(a,b)
static inline float nx_fp_sum(nx_fp_vec v) { return _mm512_reduce_add_ps(v); }
#else
typedef __m256 nx_fp_vec;
#define NX_FP_ROWS 2
#define NX_FP_WIDTH 8
#define NX_FP_FROM(p) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p)))
#define NX_FP_ZERO() _mm256_setzero_ps()
#define NX_FP_FMA(w,x,a) _mm256_fmadd_ps(w,x,a)
#define NX_FP_LOAD(p) _mm256_loadu_ps(p)
#define NX_FP_ADD(a,b) _mm256_add_ps(a,b)
static inline float nx_fp_sum(nx_fp_vec v) {
    __m128 u=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    u=_mm_add_ps(u,_mm_movehl_ps(u,u));
    return _mm_cvtss_f32(_mm_add_ss(u,_mm_movehdup_ps(u)));
}
#endif

#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline void nx_fp_run(const ggml_fp16_t * GGML_RESTRICT w, const float * GGML_RESTRICT x,
                             float * GGML_RESTRICT out, int n, int rows, int prefetch) {
#define NX_NEW_ROW(r) nx_fp_vec a##r=NX_FP_ZERO(),b##r=NX_FP_ZERO(),c##r=NX_FP_ZERO(),d##r=NX_FP_ZERO()
#define NX_UPDATE(r,s,y,j) s##r=NX_FP_FMA(NX_FP_FROM(w+(r)*n+i+(j)*NX_FP_WIDTH),y,s##r)
#define NX_REDUCE(r) out[r]=nx_fp_sum(NX_FP_ADD(NX_FP_ADD(a##r,b##r),NX_FP_ADD(c##r,d##r)))
#if NX_FP_ROWS == 4
#define NX_SHARE(s,j) do { const nx_fp_vec u=NX_FP_LOAD(x+i+(j)*NX_FP_WIDTH); \
    NX_UPDATE(0,s,u,j); NX_UPDATE(1,s,u,j); NX_UPDATE(2,s,u,j); NX_UPDATE(3,s,u,j); } while (0)
#else
#define NX_SHARE(s,j) do { const nx_fp_vec u=NX_FP_LOAD(x+i+(j)*NX_FP_WIDTH); \
    NX_UPDATE(0,s,u,j); NX_UPDATE(1,s,u,j); } while (0)
#endif
    for (;rows>=NX_FP_ROWS;rows-=NX_FP_ROWS,w+=NX_FP_ROWS*n,out+=NX_FP_ROWS) {
        NX_NEW_ROW(0); NX_NEW_ROW(1);
#if NX_FP_ROWS == 4
        NX_NEW_ROW(2); NX_NEW_ROW(3);
#endif
        for (int i=0;i<n;i+=4*NX_FP_WIDTH) {
            if (prefetch && rows>=2*NX_FP_ROWS) {
                for (int r=0;r<NX_FP_ROWS;r++) {
                    const char * q=(const char *)(w+(r+NX_FP_ROWS)*n+i);
                    _mm_prefetch(q,_MM_HINT_T0);
#if NX_FP_WIDTH == 16
                    _mm_prefetch(q+64,_MM_HINT_T0);
#endif
                }
            }
            NX_SHARE(a,0); NX_SHARE(b,1); NX_SHARE(c,2); NX_SHARE(d,3);
        }
        NX_REDUCE(0); NX_REDUCE(1);
#if NX_FP_ROWS == 4
        NX_REDUCE(2); NX_REDUCE(3);
#endif
    }
    for (int row=0; row<rows; ++row)
        type_traits_cpu[GGML_TYPE_F16].vec_dot(n,out+row,0,w+row*n,0,x,0,1);
#undef NX_NEW_ROW
#undef NX_UPDATE
#undef NX_SHARE
#undef NX_REDUCE
}

static bool nx_fp_matvec(const struct ggml_compute_params * p, struct ggml_tensor * dst) {
    struct ggml_threadpool * tp=p->threadpool;
    if (!tp || !tp->nexus_fp || p->use_ref) return false;
    const struct ggml_tensor * w=dst->src[0], * x=dst->src[1];
    if (w->type!=GGML_TYPE_F16 || x->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 ||
        w->ne[2]!=1 || w->ne[3]!=1 || x->ne[1]!=1 || x->ne[2]!=1 || x->ne[3]!=1 ||
        w->ne[0]!=x->ne[0] || w->ne[0]<256 || w->ne[0]>32768 || (w->ne[0]%64)!=0 ||
        w->ne[1]<16 || w->ne[1]>1048576 || w->ne[1]!=dst->ne[0] || dst->src[2] ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) return false;
    const int n=(int)w->ne[0], rows=(int)w->ne[1];
    // Small dynamic claims bound tail imbalance on wide MLP projections.
    const int tile= n>=2048 ? 16 : 32;
    const int chunks=(rows+tile-1)/tile;
    if (p->ith==0) {
        ++tp->nexus_fp_calls;
        atomic_store_explicit(&tp->current_chunk,p->nth,memory_order_relaxed);
    }
    if (p->nth>1) ggml_barrier(tp);
    int completed=0, claims=0;
    for (int claim=p->ith;claim<chunks;claim=atomic_fetch_add_explicit(&tp->current_chunk,1,memory_order_relaxed)) {
        const int row=claim*tile, count=MIN(tile,rows-row);
        const ggml_fp16_t * part=(const ggml_fp16_t *)w->data+(size_t)row*n;
        const float * act=(const float *)x->data;
        float * out=(float *)dst->data+row;
        if (tp->nexus_fp==2) nx_fp_run(part,act,out,n,count,1);
        else nx_fp_run(part,act,out,n,count,0);
        ++claims; completed+=count;
        if (chunks<=p->nth) break;
    }
    if (tp->nexus_trace && p->nth<=NX_TRACE_THREADS) {
        nx_trace_lane * l=tp->nexus_trace->lane+p->ith;
        l->rows+=completed; l->blocks+=claims;
    }
    return true;
}
#endif

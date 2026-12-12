// Strict routed prefill. Code compiled only for the existing F32 SIMD path.
// Grouping changes the order of independent destinations, never their K
// traversal, the expert IDs, scales or the router's later weighted sum.
#pragma once
#include "nexus-dag.h"

static inline nx_dag_plan * nx_dag_workspace(const struct ggml_compute_params * p,
        const struct ggml_tensor * w, const struct ggml_tensor * ids, int n) {
    if (!ids || ids->ne[1]<2 || ids->ne[0]<1 || ids->ne[0]>NX_DAG_CAP/ids->ne[1] ||
        w->ne[2]>NX_DAG_EXPERTS || w->type==GGML_TYPE_BF16 || n%GGML_F32_STEP ||
        !p->wdata || p->wsize<sizeof(nx_dag_plan) ||
        ((uintptr_t)p->wdata%sizeof(uint16_t))) return NULL;
    return (nx_dag_plan *)p->wdata;
}

static inline int nx_dag_pair_rows(int n, int64_t rows) {
#if defined(NX_RECT_PAIRS)
    return n<=NX_WEIGHT_MAX_K/2 && rows>=2?2:1;
#else
    (void)n;(void)rows;
    return 1;
#endif
}

static void nx_dag_prepare(const struct ggml_compute_params * p, struct ggml_tensor * t,
                           nx_dag_plan * plan, int n) {
    nx_dag_stats_v1 * c=p->threadpool->nexus_dag;
    const struct ggml_tensor * w=t->src[0], * ids=t->src[2];
    const int64_t start=c?ggml_time_us():0;
    const int rows=nx_dag_pair_rows(n,w->ne[1]);
    const int ok=nx_dag_build(plan,(const uint8_t *)ids->data,(unsigned)ids->ne[0],(unsigned)ids->ne[1],
                              ids->nb[0],ids->nb[1],(unsigned)w->ne[2],rows);
    if (!c) return;
    ++c->attempts;
    if (ok) {
        ++c->planned;
        c->logical_slots+=plan->valid;
        c->expanded_slots+=plan->effective;
        c->masked+=plan->masked;
        c->shared+=plan->shared;
        const uint64_t bytes=(uint64_t)ggml_row_size(w->type,n)*w->ne[1];
        c->prior_bytes+=bytes*plan->valid;
        c->current_bytes+=bytes*plan->effective;
        c->prior_elements+=(uint64_t)plan->valid*w->ne[1]*n;
        c->current_elements+=(uint64_t)plan->effective*w->ne[1]*n;
        for (int j=0;j<plan->jobs;++j) {
            if (plan->group[j]==w->ne[2]) continue;
            unsigned width=plan->begin[j+1]-plan->begin[j];
            c->direct+=(width==1);
            if(width==1) continue;
            while(width) {
                unsigned step=plan->best[width].width;
                ++c->paths[step-1];
                width-=step;
            }
        }
        c->workspace=sizeof(nx_dag_plan);
    }
    c->planner_us+=(uint64_t)(ggml_time_us()-start);
}

NX_FACTOR_FN bool nx_dag_expand(enum ggml_type type,const uint8_t * bytes,float * scratch,int n) {
    return nx_w_fused(type,bytes,NULL,NULL,scratch,n);
}

// The index list implies different input and output strides. Read pointers
// directly; no activation gather, intermediate output or scatter copy.
NX_ROW_INLINE void nx_dag_rect(const float * weights, const float * const * x, float * const * y,
                               int offset, int n, int width, bool pair) {
    nx_weight_sum s0=NX_WEIGHT_ZERO,s1=NX_WEIGHT_ZERO,s2=NX_WEIGHT_ZERO;
#if defined(NX_RECT_PAIRS)
    nx_weight_sum t0=NX_WEIGHT_ZERO,t1=NX_WEIGHT_ZERO,t2=NX_WEIGHT_ZERO;
#else
    (void)pair;
#endif
    for(int i=0;i<n;i+=GGML_F32_STEP) {
#if defined(NX_RECT_PAIRS)
#define NX_DAG_SECOND(j,k) if(pair) t##j.lane[k]=GGML_F32_VEC_FMA(t##j.lane[k],w1,xv);
#define NX_DAG_LOAD const GGML_F32_VEC w1=pair?GGML_F32_VEC_LOAD(weights+n+off):GGML_F32_VEC_ZERO;
#else
#define NX_DAG_SECOND(j,k)
#define NX_DAG_LOAD
#endif
#define NX_DAG_DOT(j,k) do { \
    const GGML_F32_VEC xv=GGML_F32_VEC_LOAD(x[j]+off); \
    s##j.lane[k]=GGML_F32_VEC_FMA(s##j.lane[k],w0,xv); \
    NX_DAG_SECOND(j,k) \
} while(0)
#define NX_DAG_STEP(k) do { \
    const int off=i+(k)*GGML_F32_EPR; \
    const GGML_F32_VEC w0=GGML_F32_VEC_LOAD(weights+off); \
    NX_DAG_LOAD \
    NX_DAG_DOT(0,k); NX_DAG_DOT(1,k); if(width==3) NX_DAG_DOT(2,k); \
} while(0)
        NX_DAG_STEP(0); NX_DAG_STEP(1); NX_DAG_STEP(2); NX_DAG_STEP(3);
#undef NX_DAG_STEP
#undef NX_DAG_DOT
#undef NX_DAG_LOAD
#undef NX_DAG_SECOND
    }
    y[0][offset]=nx_w_reduce(&s0); y[1][offset]=nx_w_reduce(&s1);
    if(width==3)y[2][offset]=nx_w_reduce(&s2);
#if defined(NX_RECT_PAIRS)
    if(pair) {
        y[0][offset+1]=nx_w_reduce(&t0); y[1][offset+1]=nx_w_reduce(&t1);
        if(width==3)y[2][offset+1]=nx_w_reduce(&t2);
    }
#endif
}

NX_FACTOR_FN void nx_dag_execute(const struct ggml_compute_params * p, struct ggml_tensor * t,
                                   const nx_dag_plan * plan, float * scratch) {
    const struct ggml_tensor * w=t->src[0], * x=t->src[1], * ids=t->src[2];
    struct ggml_threadpool * tp=p->threadpool;
    const int n=(int)w->ne[0];
    const int64_t tile=16, tiles=(w->ne[1]+tile-1)/tile;
    const int rows=nx_dag_pair_rows(n,w->ne[1]);
    const float * a[NX_DAG_COLUMNS];
    float * out[NX_DAG_COLUMNS];
    int64_t fast=0;
    for(int64_t job=p->ith;job<tiles*plan->jobs;job=atomic_fetch_add_explicit(&tp->current_chunk,1,memory_order_relaxed)) {
        const int64_t group=job/tiles, first=(job%tiles)*tile, end=MIN(first+tile,w->ne[1]);
        const unsigned e=plan->group[group];
        const int count=plan->begin[group+1]-plan->begin[group];
        for (int j=0;j<count;++j) {
            const unsigned ord=plan->order[plan->begin[group]+j];
            const unsigned k=ord%(unsigned)ids->ne[0],token=ord/(unsigned)ids->ne[0];
            a[j]=(const float *)((const uint8_t *)x->data+(k%x->ne[1])*x->nb[1]+token*x->nb[2]);
            out[j]=(float *)((uint8_t *)t->data+k*t->nb[1]+token*t->nb[2])+first;
        }
        if(e==w->ne[2]) {
            for(int j=0;j<count;++j) memset(out[j],0,(size_t)(end-first)*sizeof(float));
            continue;
        }
        const uint8_t * base=tp->nexus_views?tp->nexus_views[e]:(const uint8_t *)w->data+e*w->nb[2];
        const uint8_t * src=base+first*w->nb[1];
        const int height=(int)(end-first);
        if(count==1) {
            for (int r=0;r<height;++r) {
                if (!nx_w_dot(w->type,src+r*w->nb[1],a[0],out[0]+r,n))
                    atomic_store_explicit(&tp->nexus_route_error,1,memory_order_relaxed);
            }
        } else {
            for(int r=0;r<height;) {
                const bool pair=rows==2 && r+1<height;
                if(!nx_dag_expand(w->type,src+r*w->nb[1],scratch,n) ||
                    (pair && !nx_dag_expand(w->type,src+(r+1)*w->nb[1],scratch+n,n))) {
                    atomic_store_explicit(&tp->nexus_route_error,1,memory_order_relaxed);
                    break;
                }
                for(int j=0;j<count;) {
                    const int width=plan->best[count-j].width;
                    if (width==1) {
                        ggml_vec_dot_f32(n,out[j]+r,0,scratch,0,a[j],0,1);
                        if(pair) ggml_vec_dot_f32(n,out[j]+r+1,0,scratch+n,0,a[j],0,1);
                    } else if(pair) {
                        if(width==3) nx_dag_rect(scratch,a+j,out+j,r,n,3,true);
                        else nx_dag_rect(scratch,a+j,out+j,r,n,2,true);
                    } else {
                        if(width==3) nx_dag_rect(scratch,a+j,out+j,r,n,3,false);
                        else nx_dag_rect(scratch,a+j,out+j,r,n,2,false);
                    }
                    j+=width;
                }
                r+=1+pair;
            }
        }
        fast+=(int64_t)count*height;
    }
    tp->nexus_weight_stats->lane[p->ith].fast+=fast;
    tp->nexus_weight_stats->lane[p->ith].fast_routed+=fast;
}

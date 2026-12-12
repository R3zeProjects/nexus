// One bounded path per matrix, stored inside the CPU operation's existing
// scratch. No persistent weights, no approximation and no token dropping.
// The planner itself is independent of GGML so a test can enumerate all
// admissible schedules and check shortest-path optimality.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define NX_DAG_CAP 1024
#define NX_DAG_EXPERTS 512
#define NX_DAG_COLUMNS 64

typedef struct {
    uint16_t operands, singletons;
    uint8_t width;
} nx_dag_path;

// Edges add a 1-, 2- or 3-column kernel. Kernels of width 1 use independent
// scalar rows. The larger rectangles share activations across the two
// rows on AVX-512, with one column-vector load per row for weights.
// Minimize logical K-vector input reads, then the number of unpaired tails.
// Examples for 2 rows: 4 columns -> 2+2, not 3+1; 7 -> 3+2+2.
static inline void nx_dag_paths(nx_dag_path * best, unsigned n, unsigned rows) {
    best[0].operands=best[0].singletons=0;
    best[0].width=0;
    for (unsigned j=1;j<=n;++j) {
        best[j].operands=UINT16_MAX;
        best[j].singletons=UINT16_MAX;
        for (unsigned w=1;w<=3 && w<=j;++w) {
            const unsigned cost=best[j-w].operands+(w==1?2*rows:(w+rows));
            const unsigned tail=best[j-w].singletons+(w==1);
            if (cost<best[j].operands || (cost==best[j].operands && tail<=best[j].singletons)) {
                best[j].operands=(uint16_t)cost;
                best[j].singletons=(uint16_t)tail;
                best[j].width=(uint8_t)w;
            }
        }
    }
}

typedef struct {
    uint16_t order[NX_DAG_CAP], begin[NX_DAG_CAP+1], group[NX_DAG_CAP];
    uint16_t cursor[NX_DAG_EXPERTS+1], count[NX_DAG_EXPERTS+1];
    nx_dag_path best[NX_DAG_COLUMNS+1];
    uint16_t jobs, valid, effective, shared, masked, largest;
} nx_dag_plan;

// Group disjoint output columns by expert using a stable counting sort.
// Every ordinal is written once; -1 is the final zero-fill bucket.
// The planner uses no future token, logits, statistics or cache hit.
static inline int nx_dag_build(nx_dag_plan * plan, const uint8_t * ids,
        unsigned picks, unsigned tokens, size_t rank_stride, size_t token_stride,
        unsigned experts, unsigned rows) {
    plan->jobs=0;
    if (!picks || !tokens || !experts || experts>NX_DAG_EXPERTS ||
        picks>NX_DAG_CAP/tokens || !rows || rows>2) return 0;
    memset(plan->count,0,(experts+1)*sizeof(*plan->count));
    const unsigned total=picks*tokens;
    for (unsigned token=0;token<tokens;++token) for (unsigned k=0;k<picks;++k) {
        int32_t id;
        memcpy(&id,ids+token*token_stride+k*rank_stride,4);
        if (id < -1 || id>=(int32_t)experts) return 0; // let the strict kernel refuse
        const unsigned e=id<0?experts:(unsigned)id;
        plan->group[token*picks+k]=(uint16_t)e; // temporary, overwritten below
        ++plan->count[e];
    }
    unsigned start=0;
    for(unsigned e=0;e<=experts;++e) {
        plan->cursor[e]=(uint16_t)start;
        start+=plan->count[e];
    }
    for(unsigned r=0;r<total;++r)
        plan->order[plan->cursor[plan->group[r]]++]=(uint16_t)r;
    plan->masked=plan->count[experts];
    plan->valid=(uint16_t)(total-plan->masked);
    plan->effective=plan->shared=plan->largest=0;
    start=0;
    for(unsigned e=0;e<=experts;++e) {
        unsigned left=plan->count[e];
        while(left) {
            unsigned width=left>NX_DAG_COLUMNS?NX_DAG_COLUMNS:left;
            if (left==width+1) --width; // 65 -> 63+2, not 64+1
            plan->begin[plan->jobs]=(uint16_t)start;
            plan->group[plan->jobs++]=(uint16_t)e;
            if (e<experts) {
                ++plan->effective;
                plan->shared+=(width>1);
                if (width>plan->largest) plan->largest=(uint16_t)width;
            }
            left-=width;
            start+=width;
        }
    }
    plan->begin[plan->jobs]=(uint16_t)start;
    if (!plan->shared) {plan->jobs=0;return 0;}
    nx_dag_paths(plan->best,plan->largest,rows);
    return 1;
}

// Optional, synchronous CPU-only diagnostic. The caller owns the buffer.
// Install/remove only before/after a synchronized graph on a private pool.
#pragma once
#include <stdint.h>
#include <ggml-cpu.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint64_t graph_us;
    uint64_t matvec_us[7], calls[7], striped[7];
} nx_cpu_profile_v1;

// Optional per-lane decode trace. No ABI change to v1 profiles or ggml graphs.
// Every participating worker writes to a private 128-byte slot. Lane 0
// scans the completed slot after the existing node barrier. The alternating
// slot prevents an early worker clobbering the previous node's timestamps.
#define NX_TRACE_THREADS 512
typedef struct {
    int64_t start[2], done[2], graph_start, graph_done;
    uint64_t body_us, tail_us, last_count, calls, rows, blocks;
    uint64_t reserved[4];
} nx_trace_lane;
typedef struct {
    nx_trace_lane lane[NX_TRACE_THREADS];
    uint64_t graph_us, graphs, threads, dropped;
    uint64_t wall_us[12], calls[12], bytes[12], span_us[12], queue_us[12], queue_calls[12];
    int include_matrix_columns;
} nx_decode_trace_v1;
typedef struct {
    uint64_t calls, routed, graphs;
    uint64_t expected_dense, expected_routed, completed_discrepancies;
    struct { uint64_t fast, slow, fast_routed, slow_routed, expanded, shared_cols; } lane[NX_TRACE_THREADS];
} nx_weight_stats_v1;
// Optional, additive interface. Same graph and v1 struct ABI. These are
// logical operand counts for completed dense products, not DRAM counters.
typedef struct {
    uint64_t q5_blocks, q6_blocks, q4_blocks, tiles_single_column;
    uint64_t prefill_rows, rectangle_rows, shared_dot_count;
    uint64_t prior_input, prior_weights, current_input, current_weights;
} nx_factor_stats_v1;
typedef void (*nx_cpu_factor_fn_v1)(struct ggml_threadpool *, nx_factor_stats_v1 *);
typedef struct {
    uint64_t attempts, planned, planner_us, workspace;
    uint64_t logical_slots, expanded_slots, masked, shared, direct, paths[3];
    uint64_t prior_bytes, current_bytes, prior_elements, current_elements;
    uint64_t pair_dot_rows, pair_avoided_input_bytes;
} nx_dag_stats_v1;
typedef void (*nx_cpu_dag_fn_v1)(struct ggml_threadpool *, nx_dag_stats_v1 *);
// Lane zero resolves every selected expert of one routed product; the
// returned table (or NULL on failure) lives through the graph node barrier.
// Attach only on a private, idle weight-only CPU pool.
typedef const uint8_t * const * (*nx_expert_lookup_v1)(void *, const struct ggml_tensor *, const struct ggml_tensor *);
typedef int (*nx_cpu_views_fn_v1)(struct ggml_threadpool *, nx_expert_lookup_v1, void *);
typedef int (*nx_cpu_weight_fn_v1)(struct ggml_threadpool *, int mode, nx_weight_stats_v1 *);
typedef int64_t (*nx_cpu_fp_fn_v1)(struct ggml_threadpool *, int mode);
typedef void (*nx_cpu_trace_fn_v1)(struct ggml_threadpool *, nx_decode_trace_v1 *);
typedef const char * (*nx_cpu_kernel_fn_v1)(void);
typedef void (*nx_cpu_profile_fn_v1)(struct ggml_threadpool *, nx_cpu_profile_v1 *);
#ifdef __cplusplus
}
#endif

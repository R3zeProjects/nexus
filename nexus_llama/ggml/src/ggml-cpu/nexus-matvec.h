// Optional backend procedure; not a new field in the public ggml ABI.
// Configure and query only at a synchronized boundary on a dedicated pool.
#pragma once
#include "ggml-cpu.h"
#include "ggml-nexus-profile.h"
#ifdef __cplusplus
extern "C" {
#endif
const char * ggml_nexus_cpu_kernel_v1(void);
void ggml_nexus_factor_v1(struct ggml_threadpool * pool, nx_factor_stats_v1 * stats);
void ggml_nexus_dag_v1(struct ggml_threadpool * pool, nx_dag_stats_v1 * stats);
int ggml_nexus_views_v1(struct ggml_threadpool * pool, nx_expert_lookup_v1 fn, void * context);
int ggml_nexus_bands_v1(struct ggml_threadpool * pool, nx_band_stats_v1 * stats);
int ggml_nexus_dense_v1(struct ggml_threadpool * pool, nx_dense_lookup_v1 fn, void * context);
int ggml_nexus_residual_v1(struct ggml_threadpool * pool, int mode, nx_residual_stats_v1 * stats);
int ggml_nexus_weight_only_v1(struct ggml_threadpool * pool, int mode, nx_weight_stats_v1 * stats);
int64_t ggml_nexus_cpu_fp_v1(struct ggml_threadpool * pool, int mode);
void ggml_nexus_cpu_trace_v1(struct ggml_threadpool * pool, nx_decode_trace_v1 * trace);
void ggml_nexus_cpu_profile_v1(struct ggml_threadpool * pool, nx_cpu_profile_v1 * profile);
int64_t ggml_nexus_cpu_stripes_v1(struct ggml_threadpool * pool, int mode);
#ifdef __cplusplus
}
#endif

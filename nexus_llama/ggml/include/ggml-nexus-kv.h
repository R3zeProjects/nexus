// Optional CPU attention-cache allocation. The scope lasts ONLY during
// synchronous context construction, not model loading or execution.
#pragma once
#include <ggml-backend.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ggml_nexus_kv_pages_v1 {
    uint64_t minimum_bytes;
    uint64_t mapped_bytes;
    uint64_t fallback_bytes;
    uint64_t mapped_buffers;
    uint64_t no_hugepage_buffers;
    int require_demand;
} ggml_nexus_kv_pages_v1;

GGML_API ggml_nexus_kv_pages_v1 * ggml_nexus_kv_scope(ggml_nexus_kv_pages_v1 * state);
GGML_API bool ggml_nexus_kv_active(void);
GGML_API ggml_backend_buffer_t ggml_nexus_alloc_zeroed_cpu_kv(struct ggml_context * ctx);
#ifdef __cplusplus
}

class nexus_kv_scope_guard {
    ggml_nexus_kv_pages_v1 * prior;
public:
    explicit nexus_kv_scope_guard(ggml_nexus_kv_pages_v1 * state) : prior(ggml_nexus_kv_scope(state)) {}
    ~nexus_kv_scope_guard() { ggml_nexus_kv_scope(prior); }
    nexus_kv_scope_guard(const nexus_kv_scope_guard&) = delete;
    nexus_kv_scope_guard& operator=(const nexus_kv_scope_guard&) = delete;
};
#endif

#ifndef NEXUS_API_H
#define NEXUS_API_H

#include "nexus.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Nexus Integration API for Inference Loop
// ============================================================================

// Callback functions for Nexus integration with Inference Server
typedef struct {
    // Memory footprint tracking
    void (*on_memory_allocated)(
        uint64_t bytes,
        int device,  // enum nexus_device
        void* user_data
    );

    void (*on_memory_freed)(
        uint64_t bytes,
        int device,
        void* user_data
    );

    // Context management (for infinite context via memory)
    void (*on_context_extend)(
        int32_t new_tokens,
        void* user_data
    );

    int (*on_context_retrieve)(
        const char* context_key,  // Hash of context
        int32_t* out_tokens,
        void* user_data
    );

    // Vector embedding GPU acceleration (for Nexus memory embeddings)
    float* (*embed_tokens_gpu)(
        const int32_t* token_ids,
        int32_t count,
        int32_t embedding_dim,
        void* user_data
    );

    // KV cache prefix reuse (multi-turn optimization)
    int (*lookup_kv_prefix)(
        const char* prompt_hash,
        int32_t* out_seq_len,
        void* user_data
    );

    // Performance monitoring
    void (*on_inference_complete)(
        float tokens_per_sec,
        float quality_score,
        void* user_data
    );

    void* user_data;
} nexus_callbacks_t;

// Inference context with Nexus integration
typedef struct {
    nexus_callbacks_t* callbacks;
    nexus_context_t* nexus_ctx;

    // Current inference state
    float current_speed_toks_per_sec;
    float current_quality_score;

    // Statistics
    uint64_t total_tokens_generated;
    uint64_t total_inference_calls;
} nexus_inference_context_t;

// Initialize inference context with Nexus
nexus_inference_context_t* nexus_inference_init(
    struct nexus_config* config,
    nexus_callbacks_t* callbacks
);

// Run inference with Nexus callbacks
int nexus_inference_step(
    nexus_inference_context_t* ctx,
    const int32_t* token_ids,
    int32_t num_tokens,
    float* out_logits,
    int32_t vocab_size
);

// Get inference stats
typedef struct {
    float avg_tokens_per_sec;
    float avg_quality_score;
    uint64_t total_tokens;
    uint64_t total_calls;
} nexus_inference_stats_t;

nexus_inference_stats_t nexus_inference_get_stats(nexus_inference_context_t* ctx);

// Cleanup
void nexus_inference_free(nexus_inference_context_t* ctx);

#ifdef __cplusplus
}
#endif

#endif // NEXUS_API_H

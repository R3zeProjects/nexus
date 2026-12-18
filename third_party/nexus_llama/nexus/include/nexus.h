#ifndef NEXUS_H
#define NEXUS_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Core Nexus Structures
// ============================================================================

// Device types for layer placement
enum nexus_device {
    NEXUS_DEVICE_GPU = 0,
    NEXUS_DEVICE_CPU_RAM = 1,
    NEXUS_DEVICE_NVME = 2,
};

// Nexus configuration
struct nexus_config {
    // Memory budgets (GB)
    float vram_budget_gb;
    float ram_budget_gb;
    float nvme_budget_gb;

    // Strategy: 0=aggressive (all GPU), 1=balanced, 2=conservative (mostly CPU)
    int strategy;

    // Optimization profile: 0=speed, 1=balanced, 2=quality
    int optimize_for;

    // Quality target (0.95 = 95% parity with full model)
    float target_quality;

    // Model info
    int32_t total_layers;
    int64_t total_params;

    // Enable features
    bool enable_speculative_decoding;
    bool enable_kv_cache_fp8;
    bool enable_moe_optimization;
    bool enable_nexus_callbacks;
};

// Nexus context (opaque handle)
typedef struct nexus_context nexus_context_t;

// ============================================================================
// Layer Management
// ============================================================================

struct nexus_layer_info {
    int32_t layer_id;
    int32_t device;              // Current placement (enum nexus_device)
    uint64_t size_bytes;         // Model weight size
    bool is_moe;                 // Is this a MoE layer?
    int32_t moe_expert_count;    // For MoE layers
    float compute_density;       // FLOPS per byte (higher = more compute)
    float memory_bandwidth;      // GB/s needed

    // Performance stats
    float latency_ms;            // Measured latency
    float throughput_toks_per_sec;
};

// ============================================================================
// Nexus API
// ============================================================================

// Initialize Nexus context
nexus_context_t* nexus_init(struct nexus_config* config);

// Get layer information
struct nexus_layer_info* nexus_get_layer(nexus_context_t* ctx, int32_t layer_id);

// Decide where to place a layer
int nexus_decide_layer_placement(
    nexus_context_t* ctx,
    struct nexus_layer_info* layer
);

// Update layer placement at runtime
int nexus_update_layer_placement(
    nexus_context_t* ctx,
    int32_t layer_id,
    int new_device
);

// Get memory stats
typedef struct {
    float vram_used_gb;
    float vram_free_gb;
    float ram_used_gb;
    float ram_free_gb;
} nexus_memory_stats_t;

nexus_memory_stats_t nexus_get_memory_stats(nexus_context_t* ctx);

// Get performance stats
typedef struct {
    float avg_tokens_per_sec;
    float avg_latency_ms;
    float quality_score;  // 0.0-1.0
} nexus_performance_stats_t;

nexus_performance_stats_t nexus_get_performance_stats(nexus_context_t* ctx);

// Cleanup
void nexus_free(nexus_context_t* ctx);

#ifdef __cplusplus
}
#endif

#endif // NEXUS_H

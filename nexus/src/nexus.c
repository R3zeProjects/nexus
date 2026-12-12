#include "nexus.h"
#include "nexus-offload.h"
#include "nexus-gpu-detect.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// ============================================================================
// Nexus Context Implementation
// ============================================================================

struct nexus_context {
    struct nexus_config config;
    nexus_offload_manager_t* offload_mgr;
    nexus_gpu_info_t gpu_info;

    // Statistics
    float avg_tokens_per_sec;
    float avg_latency_ms;
    float quality_score;

    uint64_t total_inferences;
};

// Initialize Nexus context
nexus_context_t* nexus_init(struct nexus_config* config) {
    if (!config) {
        fprintf(stderr, "ERROR: nexus_init called with NULL config\n");
        return NULL;
    }

    nexus_context_t* ctx = (nexus_context_t*)malloc(sizeof(nexus_context_t));
    if (!ctx) {
        fprintf(stderr, "ERROR: Failed to allocate nexus_context\n");
        return NULL;
    }

    // Copy configuration
    memcpy(&ctx->config, config, sizeof(*config));

    // Detect GPU
    ctx->gpu_info = nexus_detect_gpu(0);

    printf("[NEXUS] GPU Detected: %s (Compute %.1f)\n",
           ctx->gpu_info.device_name,
           (float)ctx->gpu_info.compute_major +
               (float)ctx->gpu_info.compute_minor / 10.0f);

    printf("[NEXUS] VRAM: %.1f GB available (budget: %.1f GB)\n",
           (float)ctx->gpu_info.available_memory / (1024.0f * 1024.0f * 1024.0f),
           config->vram_budget_gb);

    // Create offload manager
    ctx->offload_mgr = nexus_offload_create(
        config->total_layers,
        config->vram_budget_gb,
        config->ram_budget_gb,
        config->nvme_budget_gb,
        config->strategy == 0 ? NEXUS_STRATEGY_AGGRESSIVE :
        config->strategy == 1 ? NEXUS_STRATEGY_BALANCED :
                                NEXUS_STRATEGY_CONSERVATIVE);

    if (!ctx->offload_mgr) {
        fprintf(stderr, "ERROR: Failed to create offload manager\n");
        free(ctx);
        return NULL;
    }

    // Initialize statistics
    ctx->avg_tokens_per_sec = 0.0f;
    ctx->avg_latency_ms = 0.0f;
    ctx->quality_score = 1.0f;  // Start at perfect, may degrade with optimization
    ctx->total_inferences = 0;

    printf("[NEXUS] Context initialized successfully\n");
    printf("[NEXUS] Strategy: %s, Optimize for: %s\n",
           config->strategy == 0 ? "aggressive" :
           config->strategy == 1 ? "balanced" :
                                   "conservative",
           config->optimize_for == 0 ? "speed" :
           config->optimize_for == 1 ? "balanced" :
                                       "quality");

    return ctx;
}

// Get layer information
struct nexus_layer_info* nexus_get_layer(nexus_context_t* ctx, int32_t layer_id) {
    if (!ctx || !ctx->offload_mgr) return NULL;
    if (layer_id < 0 || layer_id >= ctx->offload_mgr->num_layers) return NULL;
    return &ctx->offload_mgr->layers[layer_id];
}

// Decide layer placement
int nexus_decide_layer_placement(
    nexus_context_t* ctx,
    struct nexus_layer_info* layer) {
    if (!ctx || !ctx->offload_mgr || !layer) return -1;
    return nexus_decide_placement(ctx->offload_mgr, layer);
}

// Update layer placement
int nexus_update_layer_placement(
    nexus_context_t* ctx,
    int32_t layer_id,
    int new_device) {
    if (!ctx || !ctx->offload_mgr) return -1;
    if (layer_id < 0 || layer_id >= ctx->offload_mgr->num_layers) return -1;

    struct nexus_layer_info* layer = &ctx->offload_mgr->layers[layer_id];
    int old_device = layer->device;

    if (old_device == new_device) return 0;  // No change

    // Update usage
    float layer_size_gb = (float)layer->size_bytes / (1024.0f * 1024.0f * 1024.0f);

    // Remove from old device
    switch (old_device) {
        case NEXUS_DEVICE_GPU:
            ctx->offload_mgr->vram_used_gb -= layer_size_gb;
            break;
        case NEXUS_DEVICE_CPU_RAM:
            ctx->offload_mgr->ram_used_gb -= layer_size_gb;
            break;
        case NEXUS_DEVICE_NVME:
            ctx->offload_mgr->nvme_used_gb -= layer_size_gb;
            break;
    }

    // Add to new device
    layer->device = new_device;
    switch (new_device) {
        case NEXUS_DEVICE_GPU:
            ctx->offload_mgr->vram_used_gb += layer_size_gb;
            break;
        case NEXUS_DEVICE_CPU_RAM:
            ctx->offload_mgr->ram_used_gb += layer_size_gb;
            break;
        case NEXUS_DEVICE_NVME:
            ctx->offload_mgr->nvme_used_gb += layer_size_gb;
            break;
    }

    if (ctx->offload_mgr->on_placement_changed) {
        ctx->offload_mgr->on_placement_changed(layer_id, new_device);
    }

    return 0;
}

// Get memory stats
nexus_memory_stats_t nexus_get_memory_stats(nexus_context_t* ctx) {
    nexus_memory_stats_t s = {0};
    if (!ctx || !ctx->offload_mgr) return s;

    nexus_offload_usage_t u = nexus_offload_get_usage(ctx->offload_mgr);
    s.vram_used_gb = u.vram_used;
    s.ram_used_gb = u.ram_used;
    s.vram_free_gb = u.vram_budget > u.vram_used ? u.vram_budget - u.vram_used : 0.0f;
    s.ram_free_gb = u.ram_budget > u.ram_used ? u.ram_budget - u.ram_used : 0.0f;
    return s;
}

// Get performance stats
nexus_performance_stats_t nexus_get_performance_stats(nexus_context_t* ctx) {
    nexus_performance_stats_t s = {0};
    if (!ctx) return s;
    s.avg_tokens_per_sec = ctx->avg_tokens_per_sec;
    s.avg_latency_ms = ctx->avg_latency_ms;
    s.quality_score = ctx->quality_score;
    return s;
}

// Cleanup
void nexus_free(nexus_context_t* ctx) {
    if (!ctx) return;

    if (ctx->offload_mgr) {
        nexus_offload_free(ctx->offload_mgr);
    }

    free(ctx);
}

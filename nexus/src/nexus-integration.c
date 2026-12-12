#include "nexus-integration.h"
#include <stdlib.h>
#include <stdio.h>

// ============================================================================
// Nexus + llama.cpp Integration Implementation
// ============================================================================

static nexus_context_t* g_nexus_ctx = NULL;

// Callback that llama.cpp calls for each layer during model loading
static int nexus_llama_layer_placement_callback(
    int32_t layer_id,
    uint64_t layer_size_bytes,
    void * nexus_context) {

    if (!nexus_context) return -1;

    nexus_context_t* ctx = (nexus_context_t*)nexus_context;

    // Create a layer descriptor for the offload manager
    struct nexus_layer_info layer = {0};
    layer.layer_id = layer_id;
    layer.size_bytes = layer_size_bytes;
    layer.is_moe = false;  // could be detected from layer_id or model metadata
    layer.moe_expert_count = 0;
    layer.compute_density = 1.0f;  // conservative; could be refined per layer type
    layer.memory_bandwidth = 100.0f;  // GB/s (placeholder)

    // Decide placement using nexus logic
    int device = nexus_decide_layer_placement(ctx, &layer);

    if (device >= 0) {
        printf("[NEXUS_INTEGRATION] Layer %d (%.2f MB) -> device %d\n",
               layer_id, (double)layer_size_bytes / (1024.0 * 1024.0), device);
    } else {
        printf("[NEXUS_INTEGRATION] ERROR: Layer %d placement failed\n", layer_id);
    }

    return device;
}

// Initialize nexus for llama integration
nexus_context_t* nexus_integration_init_for_llama(
    float vram_budget_gb,
    float ram_budget_gb,
    int32_t total_model_layers) {

    if (g_nexus_ctx) {
        printf("[NEXUS_INTEGRATION] WARNING: nexus context already initialized; freeing old one\n");
        nexus_integration_free();
    }

    struct nexus_config cfg = {0};
    cfg.vram_budget_gb = vram_budget_gb;
    cfg.ram_budget_gb = ram_budget_gb;
    cfg.nvme_budget_gb = 0.0f;  // no NVMe by default
    cfg.strategy = 1;  // balanced
    cfg.optimize_for = 0;  // speed
    cfg.target_quality = 1.0f;  // full quality
    cfg.total_layers = total_model_layers;
    cfg.total_params = 0;  // will be filled by caller if needed
    cfg.enable_speculative_decoding = false;
    cfg.enable_kv_cache_fp8 = false;
    cfg.enable_moe_optimization = false;
    cfg.enable_nexus_callbacks = true;

    g_nexus_ctx = nexus_init(&cfg);
    if (!g_nexus_ctx) {
        printf("[NEXUS_INTEGRATION] ERROR: nexus_init failed\n");
        return NULL;
    }

    printf("[NEXUS_INTEGRATION] Initialized for %d layers (VRAM: %.1f GB, RAM: %.1f GB)\n",
           total_model_layers, vram_budget_gb, ram_budget_gb);

    return g_nexus_ctx;
}

// Get the callback for llama_model_params
int nexus_integration_get_llama_callback(
    nexus_llama_placement_fn* out_callback_fn,
    void** out_context) {

    if (!g_nexus_ctx) {
        printf("[NEXUS_INTEGRATION] ERROR: nexus context not initialized\n");
        return -1;
    }

    if (out_callback_fn) {
        *out_callback_fn = nexus_llama_layer_placement_callback;
    }
    if (out_context) {
        *out_context = g_nexus_ctx;
    }

    return 0;
}

// Cleanup
void nexus_integration_free(void) {
    if (g_nexus_ctx) {
        nexus_free(g_nexus_ctx);
        g_nexus_ctx = NULL;
        printf("[NEXUS_INTEGRATION] Cleaned up\n");
    }
}

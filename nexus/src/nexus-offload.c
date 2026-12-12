#include "nexus-offload.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

// ============================================================================
// Layer Offloading Implementation
// ============================================================================

nexus_offload_manager_t* nexus_offload_create(
    int32_t num_layers,
    float vram_gb,
    float ram_gb,
    float nvme_gb,
    enum nexus_offload_strategy strategy) {

    if (num_layers <= 0) {
        fprintf(stderr, "ERROR: nexus_offload_create: num_layers must be > 0\n");
        return NULL;
    }

    nexus_offload_manager_t* mgr = (nexus_offload_manager_t*)malloc(sizeof(*mgr));
    if (!mgr) {
        fprintf(stderr, "ERROR: Failed to allocate offload manager\n");
        return NULL;
    }

    mgr->layers = (struct nexus_layer_info*)calloc(num_layers, sizeof(struct nexus_layer_info));
    if (!mgr->layers) {
        fprintf(stderr, "ERROR: Failed to allocate layers array\n");
        free(mgr);
        return NULL;
    }

    mgr->num_layers = num_layers;
    mgr->vram_budget_gb = vram_gb;
    mgr->ram_budget_gb = ram_gb;
    mgr->nvme_budget_gb = nvme_gb;

    mgr->vram_used_gb = 0.0f;
    mgr->ram_used_gb = 0.0f;
    mgr->nvme_used_gb = 0.0f;

    mgr->strategy = strategy;
    mgr->optimize_for = 0;  // Default: speed
    mgr->on_placement_changed = NULL;
    mgr->user_data = NULL;

    // Initialize layers
    for (int32_t i = 0; i < num_layers; i++) {
        mgr->layers[i].layer_id = i;
        mgr->layers[i].device = NEXUS_DEVICE_GPU;  // Start on GPU, will be adjusted
        mgr->layers[i].size_bytes = 0;
        mgr->layers[i].is_moe = false;
        mgr->layers[i].moe_expert_count = 0;
        mgr->layers[i].compute_density = 1.0f;
        mgr->layers[i].memory_bandwidth = 100.0f;  // GB/s
        mgr->layers[i].latency_ms = 0.0f;
        mgr->layers[i].throughput_toks_per_sec = 0.0f;
    }

    printf("[NEXUS_OFFLOAD] Manager created: %d layers, Strategy=%d\n",
           num_layers, strategy);
    printf("[NEXUS_OFFLOAD] VRAM: %.1f GB, RAM: %.1f GB, NVMe: %.1f GB\n",
           vram_gb, ram_gb, nvme_gb);

    return mgr;
}

// Decision logic for layer placement
int nexus_decide_placement(
    nexus_offload_manager_t* mgr,
    struct nexus_layer_info* layer) {

    if (!mgr || !layer) return -1;

    float layer_size_gb = (float)layer->size_bytes / (1024.0f * 1024.0f * 1024.0f);
    float vram_free = mgr->vram_budget_gb - mgr->vram_used_gb;
    float ram_free = mgr->ram_budget_gb - mgr->ram_used_gb;

    // Strategy 0: Aggressive (maximize GPU)
    if (mgr->strategy == NEXUS_STRATEGY_AGGRESSIVE) {
        if (vram_free >= layer_size_gb) {
            layer->device = NEXUS_DEVICE_GPU;
            mgr->vram_used_gb += layer_size_gb;
            return NEXUS_DEVICE_GPU;
        } else if (ram_free >= layer_size_gb) {
            layer->device = NEXUS_DEVICE_CPU_RAM;
            mgr->ram_used_gb += layer_size_gb;
            return NEXUS_DEVICE_CPU_RAM;
        } else {
            layer->device = NEXUS_DEVICE_NVME;
            mgr->nvme_used_gb += layer_size_gb;
            return NEXUS_DEVICE_NVME;
        }
    }

    // Strategy 1: Balanced (compute-aware)
    if (mgr->strategy == NEXUS_STRATEGY_BALANCED) {
        // High compute density layers on GPU
        if (layer->compute_density > 0.5f && vram_free >= layer_size_gb) {
            layer->device = NEXUS_DEVICE_GPU;
            mgr->vram_used_gb += layer_size_gb;
            return NEXUS_DEVICE_GPU;
        }
        // Otherwise use RAM or NVMe
        if (ram_free >= layer_size_gb) {
            layer->device = NEXUS_DEVICE_CPU_RAM;
            mgr->ram_used_gb += layer_size_gb;
            return NEXUS_DEVICE_CPU_RAM;
        }
        if (mgr->nvme_budget_gb > 0) {
            layer->device = NEXUS_DEVICE_NVME;
            mgr->nvme_used_gb += layer_size_gb;
            return NEXUS_DEVICE_NVME;
        }
    }

    // Strategy 2: Conservative (minimize VRAM)
    if (mgr->strategy == NEXUS_STRATEGY_CONSERVATIVE) {
        if (ram_free >= layer_size_gb) {
            layer->device = NEXUS_DEVICE_CPU_RAM;
            mgr->ram_used_gb += layer_size_gb;
            return NEXUS_DEVICE_CPU_RAM;
        }
        if (vram_free >= layer_size_gb) {
            layer->device = NEXUS_DEVICE_GPU;
            mgr->vram_used_gb += layer_size_gb;
            return NEXUS_DEVICE_GPU;
        }
        if (mgr->nvme_budget_gb > 0) {
            layer->device = NEXUS_DEVICE_NVME;
            mgr->nvme_used_gb += layer_size_gb;
            return NEXUS_DEVICE_NVME;
        }
    }

    // Error: No space
    fprintf(stderr, "ERROR: No space for layer %d (%.2f GB)\n",
            layer->layer_id, layer_size_gb);
    return -1;
}

// Auto-configure optimal GPU layers
int32_t nexus_auto_configure_gpu_layers(
    nexus_offload_manager_t* mgr,
    float detected_vram_gb) {

    if (!mgr) return 0;

    // Heuristic: Estimate layers that fit on GPU
    // Assume average layer is total_params / num_layers

    // For 7B: ~7GB / 32 layers = 220MB per layer
    // For 35B: ~35GB / 60 layers = 583MB per layer
    // For 70B: ~70GB / 80 layers = 875MB per layer

    float avg_layer_size_gb = 0.5f;  // Conservative estimate

    // Reserve 500MB for activations and buffers
    float usable_vram = detected_vram_gb - 0.5f;
    if (usable_vram < 0.5f) usable_vram = 0.5f;

    int32_t gpu_layers = (int32_t)(usable_vram / avg_layer_size_gb);
    if (gpu_layers < 1) gpu_layers = 1;
    if (gpu_layers > mgr->num_layers) gpu_layers = mgr->num_layers;

    printf("[NEXUS_OFFLOAD] Auto-configured: %d GPU layers (detected VRAM: %.1f GB)\n",
           gpu_layers, detected_vram_gb);

    return gpu_layers;
}

// Update layer information
void nexus_update_layer_info(
    nexus_offload_manager_t* mgr,
    int32_t layer_id,
    struct nexus_layer_info* info) {

    if (!mgr || !info) return;
    if (layer_id < 0 || layer_id >= mgr->num_layers) return;

    memcpy(&mgr->layers[layer_id], info, sizeof(struct nexus_layer_info));
}

// Get memory usage
void nexus_offload_get_usage_internal(
    nexus_offload_manager_t* mgr,
    nexus_offload_usage_t* out) {
    if (!mgr || !out) return;
    out->vram_used = mgr->vram_used_gb;
    out->vram_budget = mgr->vram_budget_gb;
    out->ram_used = mgr->ram_used_gb;
    out->ram_budget = mgr->ram_budget_gb;
    out->nvme_used = mgr->nvme_used_gb;
}

// Public wrapper (required by header)
nexus_offload_usage_t nexus_offload_get_usage(nexus_offload_manager_t* mgr) {
    nexus_offload_usage_t out = {0};
    nexus_offload_get_usage_internal(mgr, &out);
    return out;
}

// Cleanup
void nexus_offload_free(nexus_offload_manager_t* mgr) {
    if (!mgr) return;
    if (mgr->layers) free(mgr->layers);
    free(mgr);
}

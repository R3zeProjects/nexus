#ifndef NEXUS_OFFLOAD_H
#define NEXUS_OFFLOAD_H

#include "nexus.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Layer Offloading System
// ============================================================================

// Offloading strategy
enum nexus_offload_strategy {
    NEXUS_STRATEGY_AGGRESSIVE = 0,   // Maximize GPU usage
    NEXUS_STRATEGY_BALANCED = 1,     // Balance speed/memory
    NEXUS_STRATEGY_CONSERVATIVE = 2, // Minimize VRAM
};

// Layer offloading manager
typedef struct {
    struct nexus_layer_info* layers;
    int32_t num_layers;

    // Memory budgets
    float vram_budget_gb;
    float ram_budget_gb;
    float nvme_budget_gb;

    // Current usage
    float vram_used_gb;
    float ram_used_gb;
    float nvme_used_gb;

    // Strategy
    enum nexus_offload_strategy strategy;

    // Optimization target
    int optimize_for;  // 0=speed, 1=balanced, 2=quality

    // Callbacks
    void (*on_placement_changed)(int32_t layer_id, int device);
    void* user_data;
} nexus_offload_manager_t;

// Create offload manager
nexus_offload_manager_t* nexus_offload_create(
    int32_t num_layers,
    float vram_gb,
    float ram_gb,
    float nvme_gb,
    enum nexus_offload_strategy strategy
);

// Decide placement for a layer
int nexus_decide_placement(
    nexus_offload_manager_t* mgr,
    struct nexus_layer_info* layer
);

// Auto-configure optimal layers for GPU
int32_t nexus_auto_configure_gpu_layers(
    nexus_offload_manager_t* mgr,
    float detected_vram_gb
);

// Update layer info
void nexus_update_layer_info(
    nexus_offload_manager_t* mgr,
    int32_t layer_id,
    struct nexus_layer_info* info
);

// Get memory usage
typedef struct {
    float vram_used;
    float vram_budget;
    float ram_used;
    float ram_budget;
    float nvme_used;
} nexus_offload_usage_t;

nexus_offload_usage_t nexus_offload_get_usage(nexus_offload_manager_t* mgr);

// Cleanup
void nexus_offload_free(nexus_offload_manager_t* mgr);

#ifdef __cplusplus
}
#endif

#endif // NEXUS_OFFLOAD_H

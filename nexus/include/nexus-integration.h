#ifndef NEXUS_INTEGRATION_H
#define NEXUS_INTEGRATION_H

#include "nexus.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Nexus + llama.cpp Integration
// ============================================================================

// Initialize nexus for llama integration with the given VRAM budget (GB)
nexus_context_t* nexus_integration_init_for_llama(
    float vram_budget_gb,
    float ram_budget_gb,
    int32_t total_model_layers
);

// Get the callback function and user data for use with llama_model_params
typedef int (*nexus_llama_placement_fn)(int32_t, uint64_t, void*);

int nexus_integration_get_llama_callback(
    nexus_llama_placement_fn* out_callback_fn,
    void** out_context
);

// Cleanup
void nexus_integration_free(void);

#ifdef __cplusplus
}
#endif

#endif // NEXUS_INTEGRATION_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nexus.h"
#include "nexus-integration.h"

// ============================================================================
// Demo: Using Nexus with llama.cpp
// ============================================================================

/*
This demo shows how to:
1. Initialize nexus for llama integration with memory budgets
2. Get the callback function and context
3. Set up llama_model_params to use nexus for layer placement
4. Load a model (simulated in this standalone demo)

In a real scenario, you would:
- Call nexus_integration_init_for_llama() early in your llama loading code
- Extract the callback via nexus_integration_get_llama_callback()
- Set params.nexus_placement_callback and params.nexus_placement_context
- Call llama_model_load_from_file(..., params)
- Nexus would then decide where each layer is placed during load
*/

// Mock structures to simulate llama integration (in real code, these come from llama.h)
struct mock_llama_model_params {
    int (*nexus_placement_callback)(int32_t, uint64_t, void*);
    void * nexus_placement_context;
};

// Simulate what happens during llama model loading
void simulate_llama_model_loading(
    const struct mock_llama_model_params * params,
    int num_layers) {

    printf("=== Simulating llama model loading with nexus ===\n\n");

    if (!params || !params->nexus_placement_callback) {
        printf("No nexus callback set; using default n_gpu_layers\n");
        return;
    }

    printf("Nexus callback is active. Deciding placement for %d layers:\n", num_layers);
    printf("%-6s %-12s %-15s %-20s\n", "Layer", "Size (MB)", "Device", "Device Name");
    printf("%-6s %-12s %-15s %-20s\n", "------", "--------", "------", "----------");

    int gpu_layers = 0, cpu_layers = 0, nvme_layers = 0;

    for (int i = 0; i < num_layers; ++i) {
        // Simulate layer size (in real llama, this comes from the model)
        uint64_t layer_size_bytes = (i < num_layers - 1)
            ? (500ULL * 1024 * 1024)  // 500 MB per layer (typical)
            : (200ULL * 1024 * 1024); // output layer smaller

        int device = params->nexus_placement_callback(i, layer_size_bytes, params->nexus_placement_context);

        const char * device_name;
        if (device == 0) {
            device_name = "GPU";
            gpu_layers++;
        } else if (device == 1) {
            device_name = "CPU RAM";
            cpu_layers++;
        } else if (device == 2) {
            device_name = "NVMe";
            nvme_layers++;
        } else {
            device_name = "ERROR";
        }

        printf("%-6d %-12.0f %-15d %-20s\n", i, (double)layer_size_bytes / (1024 * 1024), device, device_name);
    }

    printf("\n--- Summary ---\n");
    printf("GPU layers:   %d\n", gpu_layers);
    printf("CPU layers:   %d\n", cpu_layers);
    printf("NVMe layers:  %d\n", nvme_layers);
    printf("Total:        %d\n", gpu_layers + cpu_layers + nvme_layers);
    printf("\n");
}

int main(int argc, char ** argv) {
    printf("=== Nexus + llama.cpp Integration Demo ===\n\n");

    // Step 1: Initialize nexus for a 3GB GPU, 8GB RAM budget, 32-layer model
    printf("[Step 1] Initializing nexus for llama integration...\n");
    nexus_context_t * nexus_ctx = nexus_integration_init_for_llama(
        3.0f,   // VRAM budget (GB)
        8.0f,   // RAM budget (GB)
        32      // expected model layers
    );

    if (!nexus_ctx) {
        fprintf(stderr, "ERROR: nexus_integration_init_for_llama failed\n");
        return 1;
    }
    printf("[✓] Nexus initialized\n\n");

    // Step 2: Get the callback for use with llama_model_params
    printf("[Step 2] Getting callback for llama_model_params...\n");
    int (*callback_fn)(int32_t, uint64_t, void*) = NULL;
    void * callback_ctx = NULL;

    int result = nexus_integration_get_llama_callback(&callback_fn, &callback_ctx);
    if (result != 0) {
        fprintf(stderr, "ERROR: nexus_integration_get_llama_callback failed\n");
        nexus_integration_free();
        return 1;
    }
    printf("[✓] Callback ready: %p\n", (void*)callback_fn);
    printf("[✓] Context ready: %p\n\n", callback_ctx);

    // Step 3: Simulate setting up llama_model_params
    printf("[Step 3] Setting up llama_model_params...\n");
    struct mock_llama_model_params params = {
        .nexus_placement_callback = callback_fn,
        .nexus_placement_context = callback_ctx,
    };
    printf("[✓] llama_model_params.nexus_placement_callback = %p\n", (void*)params.nexus_placement_callback);
    printf("[✓] llama_model_params.nexus_placement_context = %p\n\n", params.nexus_placement_context);

    // Step 4: Simulate llama model loading
    printf("[Step 4] Simulating llama model loading...\n\n");
    simulate_llama_model_loading(&params, 32);

    // Cleanup
    printf("[Step 5] Cleaning up...\n");
    nexus_integration_free();
    printf("[✓] Nexus cleaned up\n\n");

    printf("=== Demo Complete ===\n");
    printf("In a real scenario, llama.cpp would call nexus_placement_callback()\n");
    printf("for each layer during model loading. The callback decides:\n");
    printf("  0 (GPU)      - Layer stays on GPU for fast inference\n");
    printf("  1 (CPU_RAM)  - Layer moves to CPU RAM (slower but saves VRAM)\n");
    printf("  2 (NVMe)     - Layer is on NVMe (slowest, unlimited storage)\n");
    printf("\nThis allows nexus to optimize layer placement based on:\n");
    printf("  - Available VRAM, RAM, and NVMe space\n");
    printf("  - Layer compute density\n");
    printf("  - Memory bandwidth constraints\n");
    printf("  - Optimization strategy (speed vs quality vs memory)\n");

    return 0;
}

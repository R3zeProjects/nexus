#ifndef NEXUS_GPU_DETECT_H
#define NEXUS_GPU_DETECT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// GPU Detection & Profiling
// ============================================================================

typedef struct {
    // Device identification
    char device_name[256];
    int32_t device_id;

    // Compute capability (e.g., 8.6 for RTX 3080)
    int32_t compute_major;
    int32_t compute_minor;

    // Memory
    uint64_t total_memory;      // Total VRAM in bytes
    uint64_t available_memory;  // Currently free VRAM

    // Compute specs
    int32_t max_threads_per_block;
    int32_t multiprocessor_count;
    int32_t max_concurrent_kernels;

    // Estimated performance
    float peak_bandwidth_gb_s;    // GB/s (memory throughput)
    float peak_compute_tflops;    // TFLOPS (compute throughput)

    // Optimization support
    bool supports_fp8;            // FP8 compute
    bool supports_bf16;           // BF16 compute
    bool supports_mma;            // Matrix multiply accumulate (Tensor Cores)
} nexus_gpu_info_t;

// Detect GPU capabilities
nexus_gpu_info_t nexus_detect_gpu(int32_t device_id);

// Auto-profile optimal GPU layers for given memory budget
int32_t nexus_profile_optimal_gpu_layers(
    nexus_gpu_info_t* gpu,
    float vram_budget_gb,
    int32_t total_model_layers
);

// Get estimated inference speed for given layer count
float nexus_estimate_inference_speed(
    nexus_gpu_info_t* gpu,
    int32_t gpu_layers,
    int32_t batch_size,
    int32_t context_length
);

// Format GPU info as string (for debugging)
char* nexus_gpu_info_str(nexus_gpu_info_t* gpu, char* buffer, size_t size);

#ifdef __cplusplus
}
#endif

#endif // NEXUS_GPU_DETECT_H

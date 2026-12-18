#include "nexus-gpu-detect.h"
#include <string.h>
#include <stdio.h>

#ifdef GGML_CUDA
#include <cuda_runtime.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

// ============================================================================
// GPU Detection & Profiling
// ============================================================================

static uint64_t nexus_host_total_ram(void) {
#ifdef _WIN32
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (uint64_t)st.ullTotalPhys;
#endif
    return 0;
}

static uint64_t nexus_host_avail_ram(void) {
#ifdef _WIN32
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (uint64_t)st.ullAvailPhys;
#endif
    return 0;
}

nexus_gpu_info_t nexus_detect_gpu(int32_t device_id) {
    nexus_gpu_info_t info;
    memset(&info, 0, sizeof(info));
    info.device_id = device_id;

#ifdef GGML_CUDA
    struct cudaDeviceProp props;
    if (cudaGetDeviceProperties(&props, device_id) == cudaSuccess) {
        strncpy(info.device_name, props.name, sizeof(info.device_name) - 1);
        info.compute_major = props.major;
        info.compute_minor = props.minor;
        info.max_threads_per_block = props.maxThreadsPerBlock;
        info.multiprocessor_count = props.multiProcessorCount;
        info.max_concurrent_kernels = props.concurrentKernels;

        size_t free_b = 0, total_b = 0;
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device_id) != cudaSuccess) return info;
        // NOTE: signature is cudaMemGetInfo(&free, &total)
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            info.available_memory = (uint64_t)free_b;
            info.total_memory = (uint64_t)total_b;
        }

        if (device_id != previous) cudaSetDevice(previous);

        // Memory bandwidth from clock and bus width: 2 (DDR) * clock * bus bytes
        info.peak_bandwidth_gb_s =
            2.0f * (float)props.memoryClockRate * 1e3f * ((float)props.memoryBusWidth / 8.0f) / 1e9f;

        info.supports_bf16 = props.major >= 8;
        info.supports_fp8 = (props.major > 8) || (props.major == 8 && props.minor >= 9);
        info.supports_mma = props.major >= 7;
        return info;
    }
#endif

    // CPU / no-CUDA fallback: report host RAM so callers can still plan.
    strncpy(info.device_name, "CPU", sizeof(info.device_name) - 1);
    info.total_memory = nexus_host_total_ram();
    info.available_memory = nexus_host_avail_ram();
    info.device_id = -1; // host RAM is not VRAM
    return info;
}

int32_t nexus_profile_optimal_gpu_layers(
    nexus_gpu_info_t* gpu,
    float vram_budget_gb,
    int32_t total_model_layers) {

    if (!gpu || gpu->device_id < 0 || total_model_layers <= 0) return 0;

    float avail_gb = (float)gpu->available_memory / (1024.0f * 1024.0f * 1024.0f);
    float usable = vram_budget_gb < avail_gb ? vram_budget_gb : avail_gb;
    usable -= 0.5f;  // reserve for activations / KV buffers
    if (usable <= 0.0f) return 0;

    const float avg_layer_gb = 0.5f;  // conservative until real sizes are known
    int32_t n = (int32_t)(usable / avg_layer_gb);
    if (n > total_model_layers) n = total_model_layers;
    if (n < 0) n = 0;
    return n;
}

float nexus_estimate_inference_speed(
    nexus_gpu_info_t* gpu,
    int32_t gpu_layers,
    int32_t batch_size,
    int32_t context_length) {

    if (!gpu || gpu_layers <= 0 || batch_size <= 0) return 0.0f;

    // Memory-bound estimate: tokens/s ~ bandwidth / bytes read per token.
    // Rough heuristic only; real values come from benchmarks (Week 4).
    float bytes_per_token_gb = (float)gpu_layers * 0.5f;
    if (bytes_per_token_gb <= 0.0f) return 0.0f;
    float tps = gpu->peak_bandwidth_gb_s / bytes_per_token_gb;
    float ctx_penalty = 1.0f + (float)context_length / 32768.0f;
    return tps / ctx_penalty;
}

char* nexus_gpu_info_str(nexus_gpu_info_t* gpu, char* buffer, size_t size) {
    if (!gpu || !buffer || size == 0) return buffer;
    snprintf(buffer, size,
             "%s (id=%d, cc=%d.%d, vram=%.1f/%.1f GB, bw=%.0f GB/s)",
             gpu->device_name, gpu->device_id,
             gpu->compute_major, gpu->compute_minor,
             (double)gpu->available_memory / (1024.0 * 1024.0 * 1024.0),
             (double)gpu->total_memory / (1024.0 * 1024.0 * 1024.0),
             (double)gpu->peak_bandwidth_gb_s);
    return buffer;
}

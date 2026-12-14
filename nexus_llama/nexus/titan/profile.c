// Linux, static CPU provider. Report no device rather than inventing VRAM.
#include "nexus-gpu-detect.h"

#include <float.h>
#include <math.h>
#include <stdio.h>

nexus_gpu_info_t nexus_detect_gpu(int32_t requested) {
    (void)requested;
    return (nexus_gpu_info_t){.device_name = "CPU", .device_id = -1};
}

int32_t nexus_profile_optimal_gpu_layers(nexus_gpu_info_t *gpu, float budget, int32_t count) {
    if (!gpu || gpu->device_id < 0 || count <= 0 || !isfinite(budget) || budget <= 0.5f) return 0;
    const float free_gib = (float)gpu->available_memory * 0x1p-30f;
    const float bounded = budget < free_gib ? budget : free_gib;
    if (bounded <= 0.5f) return 0;
    const float estimate = (bounded - 0.5f) * 2.0f;
    if ((double)estimate >= (double)count) return count;
    return (int32_t)estimate;
}

float nexus_estimate_inference_speed(nexus_gpu_info_t *gpu, int32_t layers, int32_t batch, int32_t context) {
    if (!gpu || layers < 1 || batch < 1 || context < 0) return 0;
    const float rate = gpu->peak_bandwidth_gb_s;
    if (!isfinite(rate) || rate <= 0) return 0;
    const float transfer = (float)layers * 0.5f;
    if (transfer < 1 && rate > FLT_MAX * transfer) return 0;
    const float penalty = 1.0f + (float)context * 0x1p-15f;
    return (rate / transfer) / penalty;
}

char *nexus_gpu_info_str(nexus_gpu_info_t *gpu, char *out, size_t length) {
    if (!out || !length || !gpu) return out;
    (void)snprintf(out, length, "%.*s (id=%d, cc=%d.%d, vram=%.1f/%.1f GB, bw=%.0f GB/s)",
                   (int)sizeof(gpu->device_name), gpu->device_name, gpu->device_id, gpu->compute_major,
                   gpu->compute_minor, (double)gpu->available_memory * 0x1p-30,
                   (double)gpu->total_memory * 0x1p-30, (double)gpu->peak_bandwidth_gb_s);
    return out;
}

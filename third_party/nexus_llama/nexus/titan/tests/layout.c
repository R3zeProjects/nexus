// Linux x86-64 ABI fingerprint: direct layout, not bytes of uninitialized padding.
#include "nexus.h"
#include "nexus-api.h"
#include "nexus-gpu-detect.h"
#include "nexus-integration.h"
#include "nexus-kv-cache.h"
#include "nexus-offload.h"

#include <stdio.h>

#ifdef __cplusplus
#define ALIGN_OF(T) alignof(T)
#else
#define ALIGN_OF(T) _Alignof(T)
#endif
#define TYPE(T) printf(#T " %zu %zu\n", sizeof(T), (size_t) ALIGN_OF(T))
#define MEMBER(T, F) printf("  " #F " %zu %zu\n", offsetof(T, F), sizeof(((T *)0)->F))

int main(void) {
    TYPE(enum nexus_device);
    TYPE(enum nexus_offload_strategy);
    TYPE(enum nexus_kv_quant_format);
    TYPE(nexus_llama_placement_fn);
    TYPE(nexus_context_t *);
    printf("enum %d %d %d / %d %d %d / %d %d %d %d\n",
           NEXUS_DEVICE_GPU, NEXUS_DEVICE_CPU_RAM, NEXUS_DEVICE_NVME,
           NEXUS_STRATEGY_AGGRESSIVE, NEXUS_STRATEGY_BALANCED, NEXUS_STRATEGY_CONSERVATIVE,
           NEXUS_KV_QUANT_FP32, NEXUS_KV_QUANT_FP8, NEXUS_KV_QUANT_BF16, NEXUS_KV_QUANT_INT8);
    TYPE(struct nexus_config);
    MEMBER(struct nexus_config, vram_budget_gb);
    MEMBER(struct nexus_config, ram_budget_gb);
    MEMBER(struct nexus_config, nvme_budget_gb);
    MEMBER(struct nexus_config, strategy);
    MEMBER(struct nexus_config, optimize_for);
    MEMBER(struct nexus_config, target_quality);
    MEMBER(struct nexus_config, total_layers);
    MEMBER(struct nexus_config, total_params);
    MEMBER(struct nexus_config, enable_speculative_decoding);
    MEMBER(struct nexus_config, enable_kv_cache_fp8);
    MEMBER(struct nexus_config, enable_moe_optimization);
    MEMBER(struct nexus_config, enable_nexus_callbacks);
    TYPE(struct nexus_layer_info);
    MEMBER(struct nexus_layer_info, layer_id);
    MEMBER(struct nexus_layer_info, device);
    MEMBER(struct nexus_layer_info, size_bytes);
    MEMBER(struct nexus_layer_info, is_moe);
    MEMBER(struct nexus_layer_info, moe_expert_count);
    MEMBER(struct nexus_layer_info, compute_density);
    MEMBER(struct nexus_layer_info, memory_bandwidth);
    MEMBER(struct nexus_layer_info, latency_ms);
    MEMBER(struct nexus_layer_info, throughput_toks_per_sec);
    TYPE(nexus_memory_stats_t);
    MEMBER(nexus_memory_stats_t, vram_used_gb);
    MEMBER(nexus_memory_stats_t, vram_free_gb);
    MEMBER(nexus_memory_stats_t, ram_used_gb);
    MEMBER(nexus_memory_stats_t, ram_free_gb);
    TYPE(nexus_performance_stats_t);
    MEMBER(nexus_performance_stats_t, avg_tokens_per_sec);
    MEMBER(nexus_performance_stats_t, avg_latency_ms);
    MEMBER(nexus_performance_stats_t, quality_score);
    TYPE(nexus_offload_manager_t);
    MEMBER(nexus_offload_manager_t, layers);
    MEMBER(nexus_offload_manager_t, num_layers);
    MEMBER(nexus_offload_manager_t, vram_budget_gb);
    MEMBER(nexus_offload_manager_t, ram_budget_gb);
    MEMBER(nexus_offload_manager_t, nvme_budget_gb);
    MEMBER(nexus_offload_manager_t, vram_used_gb);
    MEMBER(nexus_offload_manager_t, ram_used_gb);
    MEMBER(nexus_offload_manager_t, nvme_used_gb);
    MEMBER(nexus_offload_manager_t, strategy);
    MEMBER(nexus_offload_manager_t, optimize_for);
    MEMBER(nexus_offload_manager_t, on_placement_changed);
    MEMBER(nexus_offload_manager_t, user_data);
    MEMBER(nexus_offload_manager_t, capacity);
    MEMBER(nexus_offload_manager_t, used);
    MEMBER(nexus_offload_manager_t, charges);
    TYPE(nexus_offload_usage_t);
    MEMBER(nexus_offload_usage_t, vram_used);
    MEMBER(nexus_offload_usage_t, vram_budget);
    MEMBER(nexus_offload_usage_t, ram_used);
    MEMBER(nexus_offload_usage_t, ram_budget);
    MEMBER(nexus_offload_usage_t, nvme_used);
    TYPE(nexus_gpu_info_t);
    MEMBER(nexus_gpu_info_t, device_name);
    MEMBER(nexus_gpu_info_t, device_id);
    MEMBER(nexus_gpu_info_t, compute_major);
    MEMBER(nexus_gpu_info_t, compute_minor);
    MEMBER(nexus_gpu_info_t, total_memory);
    MEMBER(nexus_gpu_info_t, available_memory);
    MEMBER(nexus_gpu_info_t, max_threads_per_block);
    MEMBER(nexus_gpu_info_t, multiprocessor_count);
    MEMBER(nexus_gpu_info_t, max_concurrent_kernels);
    MEMBER(nexus_gpu_info_t, peak_bandwidth_gb_s);
    MEMBER(nexus_gpu_info_t, peak_compute_tflops);
    MEMBER(nexus_gpu_info_t, supports_fp8);
    MEMBER(nexus_gpu_info_t, supports_bf16);
    MEMBER(nexus_gpu_info_t, supports_mma);
    TYPE(nexus_kv_cache_t);
    MEMBER(nexus_kv_cache_t, seq_len);
    MEMBER(nexus_kv_cache_t, batch_size);
    MEMBER(nexus_kv_cache_t, head_size);
    MEMBER(nexus_kv_cache_t, num_heads);
    MEMBER(nexus_kv_cache_t, quant_format);
    MEMBER(nexus_kv_cache_t, key_scale);
    MEMBER(nexus_kv_cache_t, value_scale);
    MEMBER(nexus_kv_cache_t, key_cache);
    MEMBER(nexus_kv_cache_t, value_cache);
    MEMBER(nexus_kv_cache_t, valid_seq);
    MEMBER(nexus_kv_cache_t, valid_batch);
    MEMBER(nexus_kv_cache_t, size_bytes);
    MEMBER(nexus_kv_cache_t, original_size_bytes);
    TYPE(nexus_kv_cache_compression_stats_t);
    MEMBER(nexus_kv_cache_compression_stats_t, compressed_bytes);
    MEMBER(nexus_kv_cache_compression_stats_t, original_bytes);
    MEMBER(nexus_kv_cache_compression_stats_t, compression_ratio);
    TYPE(nexus_callbacks_t);
    MEMBER(nexus_callbacks_t, on_memory_allocated);
    MEMBER(nexus_callbacks_t, on_memory_freed);
    MEMBER(nexus_callbacks_t, on_context_extend);
    MEMBER(nexus_callbacks_t, on_context_retrieve);
    MEMBER(nexus_callbacks_t, embed_tokens_gpu);
    MEMBER(nexus_callbacks_t, lookup_kv_prefix);
    MEMBER(nexus_callbacks_t, on_inference_complete);
    MEMBER(nexus_callbacks_t, user_data);
    TYPE(nexus_inference_context_t);
    MEMBER(nexus_inference_context_t, callbacks);
    MEMBER(nexus_inference_context_t, nexus_ctx);
    MEMBER(nexus_inference_context_t, current_speed_toks_per_sec);
    MEMBER(nexus_inference_context_t, current_quality_score);
    MEMBER(nexus_inference_context_t, total_tokens_generated);
    MEMBER(nexus_inference_context_t, total_inference_calls);
    TYPE(nexus_inference_stats_t);
    MEMBER(nexus_inference_stats_t, avg_tokens_per_sec);
    MEMBER(nexus_inference_stats_t, avg_quality_score);
    MEMBER(nexus_inference_stats_t, total_tokens);
    MEMBER(nexus_inference_stats_t, total_calls);
    return 0;
}

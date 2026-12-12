#ifndef NEXUS_KV_CACHE_H
#define NEXUS_KV_CACHE_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Nexus KV Cache Optimization: FP8/BF16 Quantization & Compression
// ============================================================================

// KV cache quantization schemes
enum nexus_kv_quant_format {
    NEXUS_KV_QUANT_FP32    = 0,  // No quantization (baseline)
    NEXUS_KV_QUANT_FP8     = 1,  // scaled E4M3FN (bias 7)
    NEXUS_KV_QUANT_BF16    = 2,  // BF16, nearest-even
    NEXUS_KV_QUANT_INT8    = 3,  // 8-bit signed integer (with scale)
};

// KV cache state
typedef struct {
    int32_t seq_len;
    int32_t batch_size;
    int32_t head_size;
    int32_t num_heads;

    // Current quantization scheme
    enum nexus_kv_quant_format quant_format;

    // Per-sequence scaling factors for integer quantization
    float * key_scale;    // [batch_size]
    float * value_scale;  // [batch_size]

    // Actual cache data (format depends on quant_format)
    void * key_cache;
    void * value_cache;

    int32_t valid_seq, valid_batch;

    // Both K and V plus any per-batch scales
    uint64_t size_bytes;
    uint64_t original_size_bytes;  // FP32 equivalent
} nexus_kv_cache_t;

// ============================================================================
// KV Cache API
// ============================================================================

// Create a KV cache with specified quantization
nexus_kv_cache_t* nexus_kv_cache_create(
    int32_t seq_len,
    int32_t batch_size,
    int32_t num_heads,
    int32_t head_size,
    enum nexus_kv_quant_format quant_format
);

// Quantize KV cache from FP32 to target format
int nexus_kv_cache_quantize(
    nexus_kv_cache_t* cache,
    const float * key_fp32,
    const float * value_fp32,
    int32_t seq_len,
    int32_t batch_size
);

// Dequantize KV cache back to FP32 for inference
int nexus_kv_cache_dequantize(
    nexus_kv_cache_t* cache,
    float * key_fp32_out,
    float * value_fp32_out,
    int32_t seq_len,
    int32_t batch_size
);

// Compression statistics
typedef struct {
    uint64_t compressed_bytes;
    uint64_t original_bytes;
    float compression_ratio;  // may exceed 1 for very small caches
} nexus_kv_cache_compression_stats_t;

// Get memory savings
nexus_kv_cache_compression_stats_t nexus_kv_cache_get_compression_stats(nexus_kv_cache_t* cache);

// Cleanup
void nexus_kv_cache_free(nexus_kv_cache_t* cache);

#ifdef __cplusplus
}
#endif

#endif // NEXUS_KV_CACHE_H

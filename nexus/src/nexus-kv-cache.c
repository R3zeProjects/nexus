#include "nexus-kv-cache.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

// ============================================================================
// KV Cache Quantization Implementation
// ============================================================================

// Convert FP32 to FP8 (1 sign, 5 exponent, 2 fraction) with scaling
static uint8_t fp32_to_fp8(float val, float scale) {
    // Normalize by scale
    val = val / scale;

    // Clamp to valid range
    if (val > 1.0f) val = 1.0f;
    if (val < -1.0f) val = -1.0f;

    // Convert to 8-bit fixed point [-128, 127]
    int8_t quantized = (int8_t)(val * 127.0f);
    return (uint8_t)quantized;
}

static float fp8_to_fp32(uint8_t quantized, float scale) {
    // Convert from 8-bit fixed point back to float
    float val = ((int8_t)quantized) / 127.0f;
    // Denormalize by scale
    return val * scale;
}

// Convert FP32 to BF16 (truncated FP32: 1 sign, 8 exponent, 7 fraction)
static uint16_t fp32_to_bf16(float val) {
    uint32_t f32 = *(uint32_t*)&val;
    // Truncate lower 16 bits and round
    uint32_t rounding = (f32 >> 15) & 1;
    uint16_t bf16 = (uint16_t)((f32 >> 16) + rounding);
    return bf16;
}

static float bf16_to_fp32(uint16_t bf16) {
    uint32_t f32 = ((uint32_t)bf16) << 16;
    return *(float*)&f32;
}

// Create KV cache
nexus_kv_cache_t* nexus_kv_cache_create(
    int32_t seq_len,
    int32_t batch_size,
    int32_t num_heads,
    int32_t head_size,
    enum nexus_kv_quant_format quant_format) {

    if (seq_len <= 0 || batch_size <= 0 || num_heads <= 0 || head_size <= 0) {
        fprintf(stderr, "ERROR: nexus_kv_cache_create: invalid dimensions\n");
        return NULL;
    }

    nexus_kv_cache_t* cache = (nexus_kv_cache_t*)malloc(sizeof(*cache));
    if (!cache) {
        fprintf(stderr, "ERROR: nexus_kv_cache_create: allocation failed\n");
        return NULL;
    }

    cache->seq_len = seq_len;
    cache->batch_size = batch_size;
    cache->num_heads = num_heads;
    cache->head_size = head_size;
    cache->quant_format = quant_format;

    // Calculate sizes
    uint64_t num_elements = (uint64_t)seq_len * batch_size * num_heads * head_size;
    cache->original_size_bytes = num_elements * sizeof(float);  // FP32 baseline

    // Allocate quantized cache
    uint64_t quant_element_size;
    switch (quant_format) {
        case NEXUS_KV_QUANT_FP32:
            quant_element_size = sizeof(float);
            break;
        case NEXUS_KV_QUANT_FP8:
        case NEXUS_KV_QUANT_INT8:
            quant_element_size = sizeof(uint8_t);
            break;
        case NEXUS_KV_QUANT_BF16:
            quant_element_size = sizeof(uint16_t);
            break;
        default:
            fprintf(stderr, "ERROR: nexus_kv_cache_create: unknown quant format\n");
            free(cache);
            return NULL;
    }

    cache->size_bytes = num_elements * quant_element_size;

    // Allocate K and V caches
    cache->key_cache = malloc(cache->size_bytes);
    cache->value_cache = malloc(cache->size_bytes);

    if (!cache->key_cache || !cache->value_cache) {
        fprintf(stderr, "ERROR: nexus_kv_cache_create: cache allocation failed\n");
        free(cache->key_cache);
        free(cache->value_cache);
        free(cache);
        return NULL;
    }

    // Allocate scaling factors (for INT8 / FP8)
    if (quant_format == NEXUS_KV_QUANT_INT8 || quant_format == NEXUS_KV_QUANT_FP8) {
        cache->key_scale = (float*)malloc(batch_size * sizeof(float));
        cache->value_scale = (float*)malloc(batch_size * sizeof(float));

        if (!cache->key_scale || !cache->value_scale) {
            fprintf(stderr, "ERROR: nexus_kv_cache_create: scale allocation failed\n");
            free(cache->key_cache);
            free(cache->value_cache);
            free(cache->key_scale);
            free(cache->value_scale);
            free(cache);
            return NULL;
        }

        // Initialize scales to 1.0
        for (int i = 0; i < batch_size; ++i) {
            cache->key_scale[i] = 1.0f;
            cache->value_scale[i] = 1.0f;
        }
    } else {
        cache->key_scale = NULL;
        cache->value_scale = NULL;
    }

    printf("[NEXUS_KV_CACHE] Created cache: %d×%d×%d×%d, format=%d, size=%.1f MB (%.1f MB original)\n",
           seq_len, batch_size, num_heads, head_size, quant_format,
           (double)cache->size_bytes / (1024 * 1024),
           (double)cache->original_size_bytes / (1024 * 1024));

    return cache;
}

// Quantize KV cache
int nexus_kv_cache_quantize(
    nexus_kv_cache_t* cache,
    const float * key_fp32,
    const float * value_fp32,
    int32_t seq_len,
    int32_t batch_size) {

    if (!cache || !key_fp32 || !value_fp32) return -1;
    if (seq_len > cache->seq_len || batch_size > cache->batch_size) return -1;

    uint64_t num_elements = (uint64_t)seq_len * batch_size * cache->num_heads * cache->head_size;

    switch (cache->quant_format) {
        case NEXUS_KV_QUANT_FP32:
            // No-op: copy directly
            memcpy(cache->key_cache, key_fp32, num_elements * sizeof(float));
            memcpy(cache->value_cache, value_fp32, num_elements * sizeof(float));
            break;

        case NEXUS_KV_QUANT_FP8:
        case NEXUS_KV_QUANT_INT8: {
            // Compute per-batch statistics and quantize
            uint8_t * key_q = (uint8_t*)cache->key_cache;
            uint8_t * val_q = (uint8_t*)cache->value_cache;

            for (int b = 0; b < batch_size; ++b) {
                // Find max magnitude in this batch for scaling
                float key_max = 0.0f, val_max = 0.0f;
                for (uint64_t i = 0; i < num_elements / batch_size; ++i) {
                    uint64_t idx = b * (num_elements / batch_size) + i;
                    if (fabsf(key_fp32[idx]) > key_max) key_max = fabsf(key_fp32[idx]);
                    if (fabsf(value_fp32[idx]) > val_max) val_max = fabsf(value_fp32[idx]);
                }

                // Avoid division by zero
                if (key_max < 1e-6f) key_max = 1.0f;
                if (val_max < 1e-6f) val_max = 1.0f;

                cache->key_scale[b] = key_max;
                cache->value_scale[b] = val_max;

                // Quantize this batch
                for (uint64_t i = 0; i < num_elements / batch_size; ++i) {
                    uint64_t idx = b * (num_elements / batch_size) + i;
                    key_q[idx] = fp32_to_fp8(key_fp32[idx], key_max);
                    val_q[idx] = fp32_to_fp8(value_fp32[idx], val_max);
                }
            }
            break;
        }

        case NEXUS_KV_QUANT_BF16: {
            // Convert each FP32 to BF16
            uint16_t * key_bf16 = (uint16_t*)cache->key_cache;
            uint16_t * val_bf16 = (uint16_t*)cache->value_cache;

            for (uint64_t i = 0; i < num_elements; ++i) {
                key_bf16[i] = fp32_to_bf16(key_fp32[i]);
                val_bf16[i] = fp32_to_bf16(value_fp32[i]);
            }
            break;
        }

        default:
            return -1;
    }

    return 0;
}

// Dequantize KV cache
int nexus_kv_cache_dequantize(
    nexus_kv_cache_t* cache,
    float * key_fp32_out,
    float * value_fp32_out,
    int32_t seq_len,
    int32_t batch_size) {

    if (!cache || !key_fp32_out || !value_fp32_out) return -1;

    uint64_t num_elements = (uint64_t)seq_len * batch_size * cache->num_heads * cache->head_size;

    switch (cache->quant_format) {
        case NEXUS_KV_QUANT_FP32:
            memcpy(key_fp32_out, cache->key_cache, num_elements * sizeof(float));
            memcpy(value_fp32_out, cache->value_cache, num_elements * sizeof(float));
            break;

        case NEXUS_KV_QUANT_FP8:
        case NEXUS_KV_QUANT_INT8: {
            uint8_t * key_q = (uint8_t*)cache->key_cache;
            uint8_t * val_q = (uint8_t*)cache->value_cache;

            for (int b = 0; b < batch_size; ++b) {
                for (uint64_t i = 0; i < num_elements / batch_size; ++i) {
                    uint64_t idx = b * (num_elements / batch_size) + i;
                    key_fp32_out[idx] = fp8_to_fp32(key_q[idx], cache->key_scale[b]);
                    value_fp32_out[idx] = fp8_to_fp32(val_q[idx], cache->value_scale[b]);
                }
            }
            break;
        }

        case NEXUS_KV_QUANT_BF16: {
            uint16_t * key_bf16 = (uint16_t*)cache->key_cache;
            uint16_t * val_bf16 = (uint16_t*)cache->value_cache;

            for (uint64_t i = 0; i < num_elements; ++i) {
                key_fp32_out[i] = bf16_to_fp32(key_bf16[i]);
                value_fp32_out[i] = bf16_to_fp32(val_bf16[i]);
            }
            break;
        }

        default:
            return -1;
    }

    return 0;
}

// Get compression stats
nexus_kv_cache_compression_stats_t nexus_kv_cache_get_compression_stats(nexus_kv_cache_t* cache) {
    nexus_kv_cache_compression_stats_t stats = {0};
    if (!cache) return stats;

    stats.compressed_bytes = cache->size_bytes;
    stats.original_bytes = cache->original_size_bytes;
    stats.compression_ratio = cache->original_size_bytes > 0
        ? (float)cache->size_bytes / (float)cache->original_size_bytes
        : 0.0f;

    return stats;
}

// Cleanup
void nexus_kv_cache_free(nexus_kv_cache_t* cache) {
    if (!cache) return;

    free(cache->key_cache);
    free(cache->value_cache);
    free(cache->key_scale);
    free(cache->value_scale);
    free(cache);
}

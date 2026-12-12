#include "nexus-kv-cache.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); failures++; } else { printf("ok:   %s\n", msg); } } while (0)

// Generate test data
static void generate_test_kv(float * data, int size) {
    for (int i = 0; i < size; ++i) {
        data[i] = (float)(i % 201) * 0.1f - 10.0f;  // Exercise many periods in [-10,10]
    }
}

int main(void) {
    printf("=== KV Cache Quantization Tests ===\n\n");

    // Test dimensions
    int32_t seq_len = 128, batch_size = 2, num_heads = 32, head_size = 64;
    int num_elements = seq_len * batch_size * num_heads * head_size;

    // Allocate test data
    float * key_fp32 = (float*)malloc(num_elements * sizeof(float));
    float * val_fp32 = (float*)malloc(num_elements * sizeof(float));
    float * key_out = (float*)malloc(num_elements * sizeof(float));
    float * val_out = (float*)malloc(num_elements * sizeof(float));

    generate_test_kv(key_fp32, num_elements);
    generate_test_kv(val_fp32, num_elements);

    printf("Test data: %d elements, %.1f MB\n\n", num_elements, (double)(num_elements * 4) / (1024*1024));

    // Test 1: FP32 (baseline, no compression)
    printf("--- Test 1: FP32 (no compression) ---\n");
    nexus_kv_cache_t* cache_fp32 = nexus_kv_cache_create(seq_len, batch_size, num_heads, head_size, NEXUS_KV_QUANT_FP32);
    CHECK(cache_fp32 != NULL, "FP32 cache created");

    if (cache_fp32) {
        int res = nexus_kv_cache_quantize(cache_fp32, key_fp32, val_fp32, seq_len, batch_size);
        CHECK(res == 0, "FP32 quantize (copy)");

        res = nexus_kv_cache_dequantize(cache_fp32, key_out, val_out, seq_len, batch_size);
        CHECK(res == 0, "FP32 dequantize");

        // Should match exactly
        int matches = 1;
        for (int i = 0; i < num_elements; ++i) {
            if (key_fp32[i] != key_out[i] || val_fp32[i] != val_out[i]) {
                matches = 0;
                break;
            }
        }
        CHECK(matches, "FP32: exact round-trip match");

        nexus_kv_cache_compression_stats_t stats = nexus_kv_cache_get_compression_stats(cache_fp32);
        printf("   Compression: %.1f MB -> %.1f MB (ratio: %.2f)\n",
               (double)stats.original_bytes / (1024*1024),
               (double)stats.compressed_bytes / (1024*1024),
               stats.compression_ratio);

        nexus_kv_cache_free(cache_fp32);
    }
    printf("\n");

    // Test 2: BF16 (2× compression)
    printf("--- Test 2: BF16 (2× compression) ---\n");
    nexus_kv_cache_t* cache_bf16 = nexus_kv_cache_create(seq_len, batch_size, num_heads, head_size, NEXUS_KV_QUANT_BF16);
    CHECK(cache_bf16 != NULL, "BF16 cache created");

    if (cache_bf16) {
        int res = nexus_kv_cache_quantize(cache_bf16, key_fp32, val_fp32, seq_len, batch_size);
        CHECK(res == 0, "BF16 quantize");

        res = nexus_kv_cache_dequantize(cache_bf16, key_out, val_out, seq_len, batch_size);
        CHECK(res == 0, "BF16 dequantize");

        // Check error magnitude (not exact due to rounding)
        float max_error = 0.0f;
        for (int i = 0; i < num_elements; ++i) {
            float err_k = fabsf(key_fp32[i] - key_out[i]);
            float err_v = fabsf(val_fp32[i] - val_out[i]);
            if (err_k > max_error) max_error = err_k;
            if (err_v > max_error) max_error = err_v;
        }
        printf("   Max reconstruction error: %.6f\n", max_error);
        CHECK(max_error < 0.5f, "BF16: reconstruction error < 0.5");

        nexus_kv_cache_compression_stats_t stats = nexus_kv_cache_get_compression_stats(cache_bf16);
        printf("   Compression: %.1f MB -> %.1f MB (ratio: %.2f)\n",
               (double)stats.original_bytes / (1024*1024),
               (double)stats.compressed_bytes / (1024*1024),
               stats.compression_ratio);
        CHECK(stats.compression_ratio < 0.6f && stats.compression_ratio > 0.4f, "BF16: ratio ~0.5");

        nexus_kv_cache_free(cache_bf16);
    }
    printf("\n");

    // Test 3: INT8 (4× compression)
    printf("--- Test 3: INT8 (4× compression) ---\n");
    nexus_kv_cache_t* cache_int8 = nexus_kv_cache_create(seq_len, batch_size, num_heads, head_size, NEXUS_KV_QUANT_INT8);
    CHECK(cache_int8 != NULL, "INT8 cache created");

    if (cache_int8) {
        int res = nexus_kv_cache_quantize(cache_int8, key_fp32, val_fp32, seq_len, batch_size);
        CHECK(res == 0, "INT8 quantize");

        res = nexus_kv_cache_dequantize(cache_int8, key_out, val_out, seq_len, batch_size);
        CHECK(res == 0, "INT8 dequantize");

        float max_error = 0.0f;
        for (int i = 0; i < num_elements; ++i) {
            float err_k = fabsf(key_fp32[i] - key_out[i]);
            float err_v = fabsf(val_fp32[i] - val_out[i]);
            if (err_k > max_error) max_error = err_k;
            if (err_v > max_error) max_error = err_v;
        }
        printf("   Max reconstruction error: %.6f\n", max_error);
        CHECK(max_error < 1.0f, "INT8: reconstruction error < 1.0");

        nexus_kv_cache_compression_stats_t stats = nexus_kv_cache_get_compression_stats(cache_int8);
        printf("   Compression: %.1f MB -> %.1f MB (ratio: %.2f)\n",
               (double)stats.original_bytes / (1024*1024),
               (double)stats.compressed_bytes / (1024*1024),
               stats.compression_ratio);
        CHECK(stats.compression_ratio < 0.3f && stats.compression_ratio > 0.2f, "INT8: ratio ~0.25");

        nexus_kv_cache_free(cache_int8);
    }
    printf("\n");

    // Test 4: Error handling
    printf("--- Test 4: Error handling ---\n");
    nexus_kv_cache_t* bad_cache = nexus_kv_cache_create(-1, 2, 32, 64, NEXUS_KV_QUANT_FP32);
    CHECK(bad_cache == NULL, "Invalid dims rejected");

    for (int fmt = 0; fmt < 4; ++fmt) {
        nexus_kv_cache_t * c = nexus_kv_cache_create(4, 2, 1, 1, fmt);
        CHECK(c != NULL, "partial cache create");
        if (!c) continue;
        float k[] = {1, -1, 0, 100, -100, 25};
        float v[] = {0, 0, 0, -4, 4, 0};
        CHECK(nexus_kv_cache_dequantize(c, key_out, val_out, 2, 2) != 0, "no uninitialized reads");
        CHECK(!nexus_kv_cache_quantize(c, k, v, 3, 2), "partial write");
        CHECK(!nexus_kv_cache_dequantize(c, key_out, val_out, 2, 2), "prefix read");
        CHECK(key_out[2] == 100 && val_out[2] == -4 && key_out[3] == -100 && val_out[1] == 0,
            "prefix of each batch, not a contiguous truncation");
        CHECK(nexus_kv_cache_dequantize(c, key_out, val_out, 4, 2) != 0, "reject unfilled suffix");
        CHECK(nexus_kv_cache_quantize(c, k, v, -1, 2) != 0, "reject invalid count");
        if (fmt == NEXUS_KV_QUANT_FP8) {
            CHECK(*(uint8_t *) c->key_cache == 0x7e, "FP8 uses E4M3FN rather than fixed point");
            CHECK(c->size_bytes == 32 && c->original_size_bytes == 64, "include two planes and scales");
        }
        nexus_kv_cache_free(c);
    }
    CHECK(!nexus_kv_cache_create(INT32_MAX, INT32_MAX, INT32_MAX, 32, 0), "reject overflow");
    free(key_fp32);
    free(val_fp32);
    free(key_out);
    free(val_out);

    printf("\n%s\n", failures ? "SOME TESTS FAILED" : "ALL TESTS PASSED");
    return failures ? 1 : 0;
}

/* N09a reuse fixture, not a KV implementation. Link this one object with
   one static archive at a time. Linux x86_64, default IEEE nearest mode. */
#include "nexus-kv-cache.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "cache contract failed at %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static void probe(nexus_kv_cache_t *cache, const float *keys, const float *values, int seq, int batch) {
    const float guard = -1024.0f;
    float k[10], v[10];
    for (int i = 0; i != 10; ++i) k[i] = v[i] = guard;
    CHECK(nexus_kv_cache_quantize(cache, keys, values, seq, batch) == 0);
    CHECK(cache->valid_seq == seq && cache->valid_batch == batch);
    CHECK(nexus_kv_cache_dequantize(cache, k + 1, v + 1, 2, batch) == 0);
    CHECK(k[0] == guard && v[0] == guard);
    for (int i = 4 * batch + 1; i < 10; ++i) CHECK(k[i] == guard && v[i] == guard);
    for (int b = 0; b < batch; ++b) {
        const int base = b * seq * 2;
        float k_max = 0, v_max = 0;
        for (int i = 0; i < seq * 2; ++i) {
            k_max = fmaxf(k_max, fabsf(keys[base + i]));
            v_max = fmaxf(v_max, fabsf(values[base + i]));
        }
        if (cache->quant_format == NEXUS_KV_QUANT_FP8 || cache->quant_format == NEXUS_KV_QUANT_INT8) {
            CHECK(cache->key_scale[b] == k_max && cache->value_scale[b] == v_max);
        }
        printf(" seq=%d batch=%d b=%d", seq, batch, b);
        /* These dyadic fixtures have exact BF16 and FP32 representations. */
        const float fraction = cache->quant_format == NEXUS_KV_QUANT_FP8 ? 0.0625f :
                               cache->quant_format == NEXUS_KV_QUANT_INT8 ? 0.004f : 0;
        for (int i = 0; i < 4; ++i) {
            const int pos = 1 + 4 * b + i;
            CHECK(fabsf(keys[base + i] - k[pos]) <= fraction * k_max);
            CHECK(fabsf(values[base + i] - v[pos]) <= fraction * v_max);
            printf(" %a:%a", (double)k[pos], (double)v[pos]);
        }
        putchar('\n');
    }
}

int main(void) {
    const float k[] = {1, -2, 0.5f, 4, 7, -8, 24, 0, -31, 12, 0, 32};
    const float v[] = {0, 0, 0, 0, 0, 0, 1, -0.5f, 2, -3, 0, 4};
    const float shorter_k[] = {0, -1, 0.125f, -0.25f};
    const float shorter_v[] = {10, -1, 2.5f, -5};
    const uint64_t size[] = {128, 48, 64, 48};
    for (int i = 0; i < 4; ++i) {
        nexus_kv_cache_t *cache = nexus_kv_cache_create(4, 2, 1, 2, (enum nexus_kv_quant_format)i);
        CHECK(cache && cache->valid_seq == 0 && cache->valid_batch == 0);
        const nexus_kv_cache_compression_stats_t stats = nexus_kv_cache_get_compression_stats(cache);
        CHECK(stats.compressed_bytes == size[i] && stats.original_bytes == 128);
        CHECK(stats.compression_ratio == (float)size[i] / 128.0f);
        printf("mode=%d payload=%" PRIu64 " ratio=%a\n", i, stats.compressed_bytes, (double)stats.compression_ratio);
        probe(cache, k, v, 3, 2);
        probe(cache, shorter_k, shorter_v, 2, 1);
        nexus_kv_cache_free(cache);
    }
    puts("PASS 4 cache formats, 8 writes, 12 prefix rows, 5 public C functions");
    return 0;
}

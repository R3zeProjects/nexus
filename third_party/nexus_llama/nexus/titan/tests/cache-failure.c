// Private allocator client: count each block and stop before large reserves.
#include "../titan-storage.h"
#include "nexus-kv-cache.h"

#include <stdio.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "cache allocation:%d: %s\n", __LINE__, #x); exit(1); } } while (0)
static size_t attempts, fail_at, created, released, bytes;
static void *live[5];

void *titan_test_calloc(size_t count, size_t width) {
    CHECK(count && width && count <= SIZE_MAX / width);
    if (++attempts == fail_at) return NULL;
    CHECK(count * width < 1024);
    void *block = calloc(count, width);
    CHECK(block);
    for (size_t i = 0; i < 5; ++i) {
        if (!live[i]) {
            ++created;
            bytes += count * width;
            live[i] = block;
            return block;
        }
    }
    abort();
}

void titan_test_free(void *block) {
    CHECK(block);
    for (size_t i = 0; i < 5; ++i) {
        if (live[i] == block) {
            ++released;
            live[i] = NULL;
            free(block);
            return;
        }
    }
    abort();
}

int main(void) {
    size_t faults = 0;
    for (int i = 0; i < 4; ++i) {
        const enum nexus_kv_quant_format mode = (enum nexus_kv_quant_format)i;
        const size_t blocks = mode == NEXUS_KV_QUANT_FP8 || mode == NEXUS_KV_QUANT_INT8 ? 5 : 3;
        for (size_t n = 1; n <= blocks; ++n) {
            attempts = 0;
            fail_at = n;
            CHECK(!nexus_kv_cache_create(3, 2, 1, 4, mode));
            CHECK(attempts == n && created == released);
            ++faults;
        }
        attempts = 0;
        fail_at = 1;
        // Exact representability is checked before any allocation. The two
        // factors 2^30 * 2^31 do not fit the two-plane FP32 byte count.
        CHECK(!nexus_kv_cache_create(INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX, mode));
        CHECK(!nexus_kv_cache_create(1 << 30, 1 << 30, 2, 1, mode));
        CHECK(attempts == 0);
        // Immediately below the latter shape: representable. Inject failure
        // at the first tiny control allocation; no huge request is issued.
        CHECK(!nexus_kv_cache_create((1 << 30) - 1, 1 << 30, 2, 1, mode));
        CHECK(attempts == 1 && created == released);
        attempts = 0;
        fail_at = 0;
        bytes = 0;
        nexus_kv_cache_t *cache = nexus_kv_cache_create(3, 2, 1, 4, mode);
        CHECK(cache && attempts == blocks);
        CHECK(bytes == sizeof(*cache) + cache->size_bytes);
        const float k[24] = {1}, v[24] = {2};
        float a[24], b[24];
        CHECK(!nexus_kv_cache_quantize(cache, k, v, 3, 2));
        CHECK(!nexus_kv_cache_dequantize(cache, a, b, 3, 2));
        CHECK(attempts == blocks && a[0] == 1 && b[0] == 2);
        nexus_kv_cache_free(cache);
        CHECK(created == released);
    }
    CHECK(faults == 16);
    printf("cache allocation faults=%zu shapes=12 created=%zu released=%zu live=0 PASS\n",
           faults, created, released);
    return 0;
}

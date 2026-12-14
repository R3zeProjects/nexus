// Candidate-only negative and numerical tests. No invalid addresses are used.
#include "nexus-kv-cache.h"

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks;
#define CHECK(x) do { ++checks; if (!(x)) { fprintf(stderr, "cache bounds:%d: %s\n", __LINE__, #x); exit(1); } } while (0)

enum { n = 24 };
struct snapshot {
    unsigned char keys[n * sizeof(float)], values[n * sizeof(float)];
    float ks[2], vs[2];
    size_t bytes;
};

static struct snapshot capture(nexus_kv_cache_t *c) {
    struct snapshot s = {0};
    s.bytes = (size_t)(c->size_bytes - (c->key_scale ? 16u : 0u)) / 2;
    CHECK(s.bytes <= sizeof s.keys);
    memcpy(s.keys, c->key_cache, s.bytes);
    memcpy(s.values, c->value_cache, s.bytes);
    if (c->key_scale) {
        memcpy(s.ks, c->key_scale, sizeof s.ks);
        memcpy(s.vs, c->value_scale, sizeof s.vs);
    }
    return s;
}

static void unchanged(nexus_kv_cache_t *c, const struct snapshot *s) {
    CHECK(c->valid_seq == 3 && c->valid_batch == 2);
    CHECK(!memcmp(s->keys, c->key_cache, s->bytes));
    CHECK(!memcmp(s->values, c->value_cache, s->bytes));
    if (c->key_scale) {
        CHECK(!memcmp(s->ks, c->key_scale, sizeof s->ks));
        CHECK(!memcmp(s->vs, c->value_scale, sizeof s->vs));
    }
}

static void no_output(const float *a, const float *b) {
    for (int i = 0; i < n; ++i) CHECK(a[i] == 65537 && b[i] == 65539);
}

static void invalid(enum nexus_kv_quant_format mode) {
    nexus_kv_cache_t *c = nexus_kv_cache_create(3, 2, 2, 2, mode);
    CHECK(c);
    float k[n], v[n], a[n], b[n];
    for (int i = 0; i < n; ++i) {
        k[i] = (float)i;
        v[i] = 100 - (float)i;
        a[i] = 65537;
        b[i] = 65539;
    }
    CHECK(nexus_kv_cache_dequantize(c, a, b, 1, 1) == -1);
    no_output(a, b);
    CHECK(!nexus_kv_cache_quantize(c, k, v, 3, 2));
    const struct snapshot stored = capture(c);
    k[0] = 1000;
    v[0] = -500;
    CHECK(nexus_kv_cache_quantize(c, NULL, v, 3, 2) == -1);
    CHECK(nexus_kv_cache_quantize(c, k, NULL, 3, 2) == -1);
    CHECK(nexus_kv_cache_dequantize(c, NULL, b, 3, 2) == -1);
    CHECK(nexus_kv_cache_dequantize(c, a, NULL, 3, 2) == -1);
    no_output(a, b);
    const int32_t bad[][2] = {{0, 1}, {-1, 2}, {3, 0}, {3, -1}, {4, 1}, {1, 3},
                              {INT32_MIN, 1}, {INT32_MAX, INT32_MAX}};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
        CHECK(nexus_kv_cache_quantize(c, k, v, bad[i][0], bad[i][1]) == -1);
        CHECK(nexus_kv_cache_dequantize(c, a, b, bad[i][0], bad[i][1]) == -1);
        no_output(a, b);
        unchanged(c, &stored);
    }
    const float bad_value[] = {NAN, INFINITY, -INFINITY};
    for (size_t j = 0; j < 3; ++j) {
        for (int plane = 0; plane < 2; ++plane) {
            float *target = plane ? k : v;
            const float previous = target[n - 1];
            target[n - 1] = bad_value[j];
            CHECK(nexus_kv_cache_quantize(c, k, v, 3, 2) == -1);
            target[n - 1] = previous;
            unchanged(c, &stored);
        }
    }
    CHECK(!nexus_kv_cache_quantize(c, k, v, 1, 1));
    CHECK(c->valid_seq == 1 && c->valid_batch == 1);
    CHECK(nexus_kv_cache_dequantize(c, a, b, 2, 1) == -1);
    CHECK(nexus_kv_cache_dequantize(c, a, b, 1, 2) == -1);
    no_output(a, b);
    CHECK(!nexus_kv_cache_dequantize(c, a, b, 1, 1));
    CHECK(a[0] == 1000 && b[0] == -500);
    CHECK(a[4] == 65537 && b[4] == 65539);
    nexus_kv_cache_free(c);
}

static void extremes(enum nexus_kv_quant_format mode) {
    nexus_kv_cache_t *c = nexus_kv_cache_create(1, 1, 1, 1, mode);
    CHECK(c);
    const float values[] = {FLT_MAX, -FLT_MAX, FLT_MIN, -FLT_MIN, FLT_TRUE_MIN, -FLT_TRUE_MIN, 0, -0.0f};
    const nexus_kv_cache_compression_stats_t s = nexus_kv_cache_get_compression_stats(c);
    if (mode == NEXUS_KV_QUANT_FP8 || mode == NEXUS_KV_QUANT_INT8)
        CHECK(s.original_bytes == 8 && s.compressed_bytes == 10 && s.compression_ratio == 1.25f);
    for (size_t i = 0; i < sizeof values / sizeof *values; ++i) {
        const float k = values[i], v = -k;
        float a = 1, b = 1;
        CHECK(!nexus_kv_cache_quantize(c, &k, &v, 1, 1));
        CHECK(!nexus_kv_cache_dequantize(c, &a, &b, 1, 1));
        CHECK(isfinite(a) && isfinite(b));
        float expected = k;
        if (mode == NEXUS_KV_QUANT_BF16) {
            if (fabsf(k) == FLT_MAX) expected = copysignf(0x1.fep127f, k);
            if (fabsf(k) == FLT_TRUE_MIN) expected = copysignf(0, k);
        }
        CHECK(a == expected && b == -expected);
        if (mode == NEXUS_KV_QUANT_FP32 || mode == NEXUS_KV_QUANT_BF16)
            CHECK(!!signbit(a) == !!signbit(k) && !!signbit(b) == !!signbit(v));
    }
    CHECK(fegetround() == FE_TONEAREST);
    nexus_kv_cache_free(c);
}

int main(void) {
    CHECK(fegetround() == FE_TONEAREST);
    nexus_kv_cache_free(NULL);
    const nexus_kv_cache_compression_stats_t z = nexus_kv_cache_get_compression_stats(NULL);
    CHECK(!z.original_bytes && !z.compressed_bytes && !z.compression_ratio);
    float a = 1, b = 2;
    CHECK(nexus_kv_cache_quantize(NULL, &a, &b, 1, 1) == -1);
    CHECK(nexus_kv_cache_dequantize(NULL, &a, &b, 1, 1) == -1 && a == 1 && b == 2);
    CHECK(!nexus_kv_cache_create(1, 1, 1, 1, (enum nexus_kv_quant_format)-1));
    CHECK(!nexus_kv_cache_create(1, 1, 1, 1, (enum nexus_kv_quant_format)4));
    for (int i = 0; i < 4; ++i) {
        const enum nexus_kv_quant_format mode = (enum nexus_kv_quant_format)i;
        for (int32_t bad = -1; bad <= 0; ++bad) {
            CHECK(!nexus_kv_cache_create(bad, 1, 1, 1, mode));
            CHECK(!nexus_kv_cache_create(1, bad, 1, 1, mode));
            CHECK(!nexus_kv_cache_create(1, 1, bad, 1, mode));
            CHECK(!nexus_kv_cache_create(1, 1, 1, bad, mode));
        }
        invalid(mode);
        extremes(mode);
    }
    printf("cache boundary assertions=%d PASS\n", checks);
    return 0;
}

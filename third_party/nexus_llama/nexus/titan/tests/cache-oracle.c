// Positive C11 oracle. Compile once against the unchanged public headers;
// link that single object to each implementation in a separate process.
#include "nexus-kv-cache.h"

#include <fenv.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "cache oracle:%d: %s\n", __LINE__, #x); exit(1); } } while (0)
static uint64_t signature = UINT64_C(14695981039346656037);

static void capture(const void *src, size_t count) {
    const unsigned char *p = src;
    for (size_t n = 0; n < count; ++n) {
        signature ^= p[n];
        signature *= UINT64_C(1099511628211);
    }
}

static float pattern(uint32_t bits) {
    float x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

static uint32_t binary(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    return bits;
}

// All finite BF16 upper words, both signs, either side of the midpoint
// and the maximal tail. Check storage and reconstruction independently.
static size_t bfloat(void) {
    const unsigned tails[5] = {0, 0x7fff, 0x8000, 0x8001, 0xffff};
    enum { width = 256 };
    float k[width], v[width], a[width], b[width];
    nexus_kv_cache_t *c = nexus_kv_cache_create(1, 1, 1, width, NEXUS_KV_QUANT_BF16);
    CHECK(c);
    size_t count = 0;
    for (size_t j = 0; j < 5; ++j) {
        for (unsigned base = 0; base < 0x7f80; base += width) {
            for (unsigned i = 0; i < width; ++i) {
                unsigned hi = base + i;
                if (hi >= 0x7f80) hi = 0;
                k[i] = pattern((hi << 16) | tails[j]);
                v[i] = -k[i];
            }
            CHECK(!nexus_kv_cache_quantize(c, k, v, 1, 1));
            CHECK(!nexus_kv_cache_dequantize(c, a, b, 1, 1));
            for (unsigned i = 0; i < width && base + i < 0x7f80; ++i) {
                unsigned hi = base + i;
                if (hi < 0x7f7f && (tails[j] > 32768 || (tails[j] == 32768 && (hi & 1)))) ++hi;
                CHECK(((const uint16_t *)c->key_cache)[i] == hi);
                CHECK(((const uint16_t *)c->value_cache)[i] == (hi | 0x8000));
                CHECK(binary(a[i]) == (hi << 16));
                CHECK(binary(b[i]) == ((hi | 0x8000) << 16));
                count += 2;
            }
            capture(a, sizeof a);
            capture(b, sizeof b);
        }
    }
    nexus_kv_cache_free(c);
    return count;
}

// Build the positive E4M3FN lattice by addition, not by using the encoder.
// The exact endpoint 448 sets both scales, making the input gain exactly 1.
static size_t e4m3(void) {
    float grid[127] = {0};
    for (int i = 0; i < 126; ++i)
        grid[i + 1] = grid[i] + ldexpf(1.0f, i < 16 ? -9 : i / 8 - 10);
    CHECK(grid[1] == 0x1p-9f && grid[56] == 1.0f && grid[126] == 448);
    enum { width = 126 * 4 + 1 };
    unsigned expected[width];
    float k[width], v[width], a[width], b[width];
    for (unsigned i = 0; i < 126; ++i) {
        const float mid = (grid[i] + grid[i + 1]) / 2;
        k[4 * i] = grid[i];
        k[4 * i + 1] = nextafterf(mid, 0);
        k[4 * i + 2] = mid;
        k[4 * i + 3] = nextafterf(mid, 448);
        expected[4 * i] = expected[4 * i + 1] = i;
        expected[4 * i + 2] = i + (i & 1u);
        expected[4 * i + 3] = i + 1;
    }
    k[width - 1] = 448;
    expected[width - 1] = 126;
    for (int i = 0; i < width; ++i) v[i] = -k[i];
    nexus_kv_cache_t *c = nexus_kv_cache_create(1, 1, 1, width, NEXUS_KV_QUANT_FP8);
    CHECK(c && !nexus_kv_cache_quantize(c, k, v, 1, 1));
    CHECK(c->key_scale[0] == 448 && c->value_scale[0] == 448);
    CHECK(!nexus_kv_cache_dequantize(c, a, b, 1, 1));
    for (int i = 0; i < width; ++i) {
        const unsigned q = expected[i];
        CHECK(((const unsigned char *)c->key_cache)[i] == q);
        CHECK(((const unsigned char *)c->value_cache)[i] == (q | 128));
        CHECK(binary(a[i]) == binary(grid[q]));
        CHECK(binary(b[i]) == binary(q ? -grid[q] : 0));
    }
    capture(a, sizeof a);
    capture(b, sizeof b);
    nexus_kv_cache_free(c);
    return 2 * width;
}

static size_t integer8(void) {
    enum { width = 127 * 3 + 1 };
    float k[width], v[width], a[width], b[width];
    int expected[width];
    for (int i = 0; i < 127; ++i) {
        const float mid = (float)i + 0.5f;
        k[3 * i] = nextafterf(mid, 0);
        k[3 * i + 1] = mid;
        k[3 * i + 2] = nextafterf(mid, 127);
        expected[3 * i] = i;
        expected[3 * i + 1] = expected[3 * i + 2] = i + 1;
    }
    k[width - 1] = 127;
    expected[width - 1] = 127;
    for (int i = 0; i < width; ++i) v[i] = -k[i];
    nexus_kv_cache_t *c = nexus_kv_cache_create(1, 1, 1, width, NEXUS_KV_QUANT_INT8);
    CHECK(c && !nexus_kv_cache_quantize(c, k, v, 1, 1));
    CHECK(c->key_scale[0] == 127 && c->value_scale[0] == 127);
    CHECK(!nexus_kv_cache_dequantize(c, a, b, 1, 1));
    for (int i = 0; i < width; ++i) {
        CHECK(((const int8_t *)c->key_cache)[i] == expected[i]);
        CHECK(((const int8_t *)c->value_cache)[i] == -expected[i]);
        CHECK(binary(a[i]) == binary((float)expected[i]));
        CHECK(binary(b[i]) == binary((float)-expected[i]));
    }
    capture(a, sizeof a);
    capture(b, sizeof b);
    nexus_kv_cache_free(c);
    return 2 * width;
}

static uint32_t state = 0x261214u;
static float sample(void) {
    state = state * 1664525u + 1013904223u;
    return (float)((int32_t)(state & 65535u) - 32768) / 512.0f;
}

static size_t shapes(void) {
    enum { max_elements = 7 * 3 * 3 * 5 };
    float k[max_elements], v[max_elements], a[max_elements + 1], b[max_elements + 1];
    size_t total = 0;
    for (int mode = 0; mode != 4; ++mode) {
        const size_t widths[4] = {4, 1, 2, 1};
        const size_t unit = widths[mode];
        for (int shape = 0; shape < 24; ++shape) {
            const int seq = 2 + shape % 6, batch = 1 + shape % 3;
            const int heads = 1 + (shape / 2) % 3, dim = 1 + (shape / 3) % 5;
            const size_t row = (size_t)heads * (size_t)dim;
            const uint64_t capacity = (size_t)seq * (size_t)batch * row;
            nexus_kv_cache_t *c = nexus_kv_cache_create(seq, batch, heads, dim,
                                                        (enum nexus_kv_quant_format)mode);
            CHECK(c);
            const nexus_kv_cache_compression_stats_t stats = nexus_kv_cache_get_compression_stats(c);
            CHECK(stats.original_bytes == 8 * capacity);
            CHECK(stats.compressed_bytes == 2 * capacity * unit + (unit == 1 ? 8 * (size_t)batch : 0));
            CHECK(stats.compression_ratio == (float)((double)stats.compressed_bytes / (double)stats.original_bytes));
            for (int step = 0; step < 3; ++step) {
                const int written = step == 0 ? seq : step == 1 ? seq - 1 : 1;
                const int batches = step < 2 ? batch : 1;
                const int read = step == 1 ? 1 : written;
                const size_t stride = row * (size_t)written;
                const size_t cells = row * (size_t)read;
                const size_t used = cells * (size_t)batches;
                for (size_t i = 0; i < stride * (size_t)batches; ++i) {
                    k[i] = step == 2 ? -0.0f : sample();
                    v[i] = step == 0 ? sample() * 0x1p-10f : sample() * 0x1p10f;
                }
                CHECK(!nexus_kv_cache_quantize(c, k, v, written, batches));
                CHECK(c->valid_batch == batches && c->valid_seq == written);
                a[used] = b[used] = -129;
                CHECK(!nexus_kv_cache_dequantize(c, a, b, read, batches));
                CHECK(a[used] == -129 && b[used] == -129);
                for (size_t j = 0; j < (size_t)batches; ++j) {
                    const size_t offset = j * row * (size_t)seq * unit;
                    capture((unsigned char *)c->key_cache + offset, stride * unit);
                    capture((unsigned char *)c->value_cache + offset, stride * unit);
                    if (mode == NEXUS_KV_QUANT_FP32) {
                        CHECK(!memcmp(k + j * stride, a + j * cells, cells * sizeof(float)));
                        CHECK(!memcmp(v + j * stride, b + j * cells, cells * sizeof(float)));
                    }
                    if (unit == 1) {
                        float kp = 0, vp = 0;
                        for (size_t i = 0; i < stride; ++i) {
                            kp = fmaxf(kp, fabsf(k[j * stride + i]));
                            vp = fmaxf(vp, fabsf(v[j * stride + i]));
                        }
                        CHECK(c->key_scale[j] == kp && c->value_scale[j] == vp);
                    }
                }
                capture(a, used * sizeof(float));
                capture(b, used * sizeof(float));
                ++total;
            }
            nexus_kv_cache_free(c);
        }
    }
    return total;
}

int main(void) {
    CHECK(sizeof(float) == 4 && fegetround() == FE_TONEAREST);
    const size_t bf = bfloat();
    const size_t fp8 = e4m3();
    const size_t i8 = integer8();
    const size_t writes = shapes();
    printf("cache oracle bf16=%zu e4m3=%zu int8=%zu pairs=%zu signature=%016" PRIx64 "\n",
           bf, fp8, i8, writes, signature);
    return 0;
}

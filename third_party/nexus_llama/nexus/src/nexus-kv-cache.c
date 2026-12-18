#include "nexus-kv-cache.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// The allocated layout is [batch, capacity, heads, dim]; host input and
// output have no padding. Reads may request a shorter prefix of every batch.
static size_t width(enum nexus_kv_quant_format format) {
    switch (format) {
        case NEXUS_KV_QUANT_FP32: return 4;
        case NEXUS_KV_QUANT_BF16: return 2;
        case NEXUS_KV_QUANT_FP8:
        case NEXUS_KV_QUANT_INT8: return 1;
        default: return 0;
    }
}

static bool product(size_t * n, size_t factor) {
    if (!factor || *n > SIZE_MAX / factor) return false;
    *n *= factor;
    return true;
}

nexus_kv_cache_t * nexus_kv_cache_create(int32_t seq, int32_t batch, int32_t heads,
                                         int32_t dim, enum nexus_kv_quant_format format) {
    size_t w = width(format);
    if (!w || seq <= 0 || batch <= 0 || heads <= 0 || dim <= 0) return NULL;
    size_t n = (size_t) seq;
    if (!product(&n, batch) || !product(&n, heads) || !product(&n, dim) ||
            n > SIZE_MAX / (2 * sizeof(float))) return NULL;
    nexus_kv_cache_t * c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->seq_len = seq;
    c->batch_size = batch;
    c->num_heads = heads;
    c->head_size = dim;
    c->quant_format = format;
    c->original_size_bytes = n * 2 * sizeof(float);
    c->size_bytes = n * 2 * w;
    c->key_cache = malloc(n * w);
    c->value_cache = malloc(n * w);
    if (w == 1) {
        c->key_scale = calloc((size_t) batch, sizeof(float));
        c->value_scale = calloc((size_t) batch, sizeof(float));
        c->size_bytes += (uint64_t) batch * 2 * sizeof(float);
    }
    if (!c->key_cache || !c->value_cache || (w == 1 && (!c->key_scale || !c->value_scale))) {
        nexus_kv_cache_free(c);
        return NULL;
    }
    return c;
}

static uint16_t bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    // Round even. Finite FP32 extrema saturate instead of becoming infinity.
    bits += 0x7fffu + ((bits >> 16) & 1u);
    uint16_t q = (uint16_t) (bits >> 16);
    return (q & 0x7fff) == 0x7f80 ? (uint16_t) (q - 1) : q;
}

// E4M3FN, bias 7, subnormal step 2^-9. 0x7e and 0xfe are ±448.
static uint8_t fp8(double x) {
    const unsigned sign = signbit(x) ? 128u : 0u;
    x = fabs(x);
    if (!x) return (uint8_t) sign;
    if (x >= 448) return (uint8_t) (sign | 126u);
    int exponent;
    (void) frexp(x, &exponent);
    int e = exponent + 6;
    if (e < 1) e = 1;
    double m = ldexp(x, 10 - e);
    unsigned q = (unsigned) m;
    const double r = m - q;
    q += r > 0.5 || (r == 0.5 && (q & 1u));
    return (uint8_t) (sign | ((unsigned) (e - 1) * 8 + q));
}

static double unpack_fp8(uint8_t q) {
    int e = (q >> 3) & 15;
    int m = (q & 7) + (e ? 8 : 0);
    return ldexp(q & 128 ? -m : m, e ? e - 10 : -9);
}

static void encode(enum nexus_kv_quant_format fmt, const float * src, void * dst,
                   size_t n, float * scales, int b) {
    if (fmt == NEXUS_KV_QUANT_FP32) {
        memcpy(dst, src, n * sizeof(float));
    } else if (fmt == NEXUS_KV_QUANT_BF16) {
        for (size_t i = 0; i < n; ++i) ((uint16_t *) dst)[i] = bf16(src[i]);
    } else {
        float peak = 0;
        for (size_t i = 0; i < n; ++i) {
            if (fabsf(src[i]) > peak) peak = fabsf(src[i]);
        }
        scales[b] = peak;
        double gain = peak ? (fmt == NEXUS_KV_QUANT_FP8 ? 448.0 : 127.0) / peak : 0;
        if (fmt == NEXUS_KV_QUANT_FP8) {
            for (size_t i = 0; i < n; ++i) ((uint8_t *) dst)[i] = fp8(src[i] * gain);
        } else {
            for (size_t i = 0; i < n; ++i) ((int8_t *) dst)[i] = (int8_t) lround(src[i] * gain);
        }
    }
}

static void decode(enum nexus_kv_quant_format fmt, const void * src, float * dst,
                   size_t n, const float * scales, int b) {
    if (fmt == NEXUS_KV_QUANT_FP32) {
        memcpy(dst, src, n * sizeof(float));
    } else if (fmt == NEXUS_KV_QUANT_BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits = ((uint32_t) ((const uint16_t *) src)[i]) << 16;
            memcpy(dst + i, &bits, sizeof bits);
        }
    } else if (fmt == NEXUS_KV_QUANT_FP8) {
        const double s = scales[b] / 448.0;
        for (size_t i = 0; i < n; ++i) dst[i] = (float) (unpack_fp8(((const uint8_t *) src)[i]) * s);
    } else {
        const double s = scales[b] / 127.0;
        for (size_t i = 0; i < n; ++i) dst[i] = (float) (((const int8_t *) src)[i] * s);
    }
}

int nexus_kv_cache_quantize(nexus_kv_cache_t * c, const float * k, const float * v, int32_t seq, int32_t batch) {
    if (!c || !k || !v || seq <= 0 || batch <= 0 || seq > c->seq_len || batch > c->batch_size) return -1;
    const size_t row = (size_t) c->num_heads * c->head_size, n = row * seq;
    const size_t stride = row * c->seq_len * width(c->quant_format);
    for (size_t i = 0; i < n * batch; ++i) {
        if (!isfinite(k[i]) || !isfinite(v[i])) return -1;
    }
    for (int b = 0; b < batch; ++b) {
        encode(c->quant_format, k + b*n, (char *) c->key_cache + b*stride, n, c->key_scale, b);
        encode(c->quant_format, v + b*n, (char *) c->value_cache + b*stride, n, c->value_scale, b);
    }
    c->valid_seq = seq;
    c->valid_batch = batch;
    return 0;
}

int nexus_kv_cache_dequantize(nexus_kv_cache_t * c, float * k, float * v, int32_t seq, int32_t batch) {
    if (!c || !k || !v || seq <= 0 || batch <= 0 || seq > c->valid_seq || batch > c->valid_batch) return -1;
    const size_t row = (size_t) c->num_heads * c->head_size, n = row * seq;
    const size_t stride = row * c->seq_len * width(c->quant_format);
    for (int b = 0; b < batch; ++b) {
        decode(c->quant_format, (char *) c->key_cache + b*stride, k + b*n, n, c->key_scale, b);
        decode(c->quant_format, (char *) c->value_cache + b*stride, v + b*n, n, c->value_scale, b);
    }
    return 0;
}

nexus_kv_cache_compression_stats_t nexus_kv_cache_get_compression_stats(nexus_kv_cache_t * c) {
    nexus_kv_cache_compression_stats_t s = {0};
    if (c) {
        s.compressed_bytes = c->size_bytes;
        s.original_bytes = c->original_size_bytes;
        s.compression_ratio = (float) ((double) c->size_bytes / c->original_size_bytes);
    }
    return s;
}

void nexus_kv_cache_free(nexus_kv_cache_t * c) {
    if (!c) return;
    free(c->key_cache);
    free(c->value_cache);
    free(c->key_scale);
    free(c->value_scale);
    free(c);
}

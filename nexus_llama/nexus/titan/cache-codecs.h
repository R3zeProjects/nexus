#ifndef NEXUS_TITAN_CACHE_CODECS_H
#define NEXUS_TITAN_CACHE_CODECS_H

#include "nexus-kv-cache.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128 && DBL_MANT_DIG == 53, "Requires IEEE binary32/64");

static inline uint16_t cache_bfloat(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    const uint32_t top = bits >> 16;
    const uint32_t tail = bits & UINT32_C(65535);
    // All inputs are finite. Never round a finite extremum to infinity.
    if ((top & 0x7fff) == 0x7f7f) return (uint16_t)top;
    const bool increment = tail > 32768 || (tail == 32768 && (top & 1u));
    return (uint16_t)(top + (unsigned)increment);
}

static inline uint8_t cache_e4m3(double x) {
    const unsigned sign = signbit(x) ? 128u : 0u;
    const double magnitude = fabs(x);
    if (magnitude >= 448.0) return (uint8_t)(sign | 126u);
    // The subnormal lattice and the first normal bin share a 2^-9 step.
    const int power = magnitude < 0x1p-6 ? -6 : ilogb(magnitude);
    const double scaled = scalbn(magnitude, 3 - power);
    const unsigned integral = (unsigned)scaled;
    const double fraction = scaled - (double)integral;
    const bool increment = fraction > 0.5 || (fraction == 0.5 && (integral & 1u));
    // At a bin boundary, rounding to 16 naturally carries into the next bin.
    const unsigned code = (unsigned)(power + 6) * 8u + integral + (unsigned)increment;
    return (uint8_t)(sign | code);
}

static inline double cache_e4m3_value(uint8_t code) {
    const unsigned magnitude = code & 127u;
    if (!magnitude) return 0.0;  // compatibility: both zero codes read as +0
    const int exponent = (int)(magnitude / 8u);
    const unsigned part = magnitude % 8u + (exponent ? 8u : 0u);
    const double value = scalbn((double)part, exponent ? exponent - 10 : -9);
    return code & 128u ? -value : value;
}

typedef struct {
    unsigned char *data;
    float *scales;
} titan_cache_plane;

static inline void cache_pack(enum nexus_kv_quant_format mode, titan_cache_plane plane,
                              size_t batch, const float *source, size_t count) {
    if (mode == NEXUS_KV_QUANT_FP32) {
        memcpy(plane.data, source, count * sizeof(*source));
        return;
    }
    if (mode == NEXUS_KV_QUANT_BF16) {
        uint16_t *out = (uint16_t *)plane.data;
        for (size_t i = 0; i < count; ++i) out[i] = cache_bfloat(source[i]);
        return;
    }
    float peak = 0;
    for (size_t i = 0; i < count; ++i) {
        const float magnitude = fabsf(source[i]);
        if (magnitude > peak) peak = magnitude;
    }
    plane.scales[batch] = peak;
    const bool fp8 = mode == NEXUS_KV_QUANT_FP8;
    const double gain = peak == 0 ? 0.0 : (fp8 ? 448.0 : 127.0) / (double)peak;
    if (fp8) {
        for (size_t i = 0; i < count; ++i) plane.data[i] = cache_e4m3((double)source[i] * gain);
    } else {
        int8_t *out = (int8_t *)plane.data;
        for (size_t i = 0; i < count; ++i) out[i] = (int8_t)lround((double)source[i] * gain);
    }
}

static inline void cache_unpack(enum nexus_kv_quant_format mode, titan_cache_plane plane,
                                size_t batch, float *out, size_t count) {
    if (mode == NEXUS_KV_QUANT_FP32) {
        memcpy(out, plane.data, count * sizeof(*out));
        return;
    }
    if (mode == NEXUS_KV_QUANT_BF16) {
        const uint16_t *in = (const uint16_t *)plane.data;
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits = (uint32_t)in[i] << 16;
            memcpy(out + i, &bits, sizeof bits);
        }
        return;
    }
    const bool fp8 = mode == NEXUS_KV_QUANT_FP8;
    const double limit = fp8 ? 448.0 : 127.0;
    const float peak = plane.scales[batch];
    const double factor = (double)peak / limit;
    for (size_t i = 0; i < count; ++i) {
        const double code = fp8 ? cache_e4m3_value(plane.data[i]) : (double)((const int8_t *)plane.data)[i];
        // Saturated endpoints are exactly the original peak. Avoid rounding
        // a double product just beyond the finite float range at FLT_MAX.
        out[i] = code == limit ? peak : code == -limit ? -peak : (float)(code * factor);
    }
}
#endif

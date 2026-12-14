#ifndef NEXUS_TITAN_CACHE_SHAPE_H
#define NEXUS_TITAN_CACHE_SHAPE_H

#include "nexus-kv-cache.h"
#include <stddef.h>

typedef struct {
    size_t width;
    size_t cells;
    size_t plane;
    size_t scales;
} titan_cache_layout;

static inline bool cache_layout(const nexus_kv_cache_t *c, titan_cache_layout *out) {
    if (c->seq_len <= 0 || c->batch_size <= 0 || c->num_heads <= 0 || c->head_size <= 0)
        return false;
    size_t width;
    switch (c->quant_format) {
        case NEXUS_KV_QUANT_FP32: width = 4; break;
        case NEXUS_KV_QUANT_BF16: width = 2; break;
        case NEXUS_KV_QUANT_FP8:
        case NEXUS_KV_QUANT_INT8: width = 1; break;
        default: return false;
    }
    // Prove the larger, uncompressed two-plane size first. This also bounds
    // all subsequent valid prefix lengths and the offset of every batch.
    const size_t factors[] = {(size_t)c->seq_len, (size_t)c->batch_size,
                              (size_t)c->num_heads, (size_t)c->head_size};
    size_t cells = 1;
    const size_t capacity = SIZE_MAX / (2 * sizeof(float));
    for (size_t i = 0; i < sizeof factors / sizeof *factors; ++i) {
        if (cells > capacity / factors[i]) return false;
        cells *= factors[i];
    }
    const size_t bytes = cells * width;
    const size_t scales = width == 1 ? (size_t)c->batch_size * 2 * sizeof(float) : 0;
    if (bytes > (SIZE_MAX - scales) / 2) return false;
    *out = (titan_cache_layout){width, cells, bytes, scales};
    return true;
}

typedef struct {
    size_t row;       // dense caller's elements per batch
    size_t pitch;     // owner's bytes per batch, including inactive capacity
    size_t batches;
} titan_cache_span;

// The cache is owned and its capacity, format and pointer fields are immutable
// for the caller. A shorter read is a prefix of each batch, not of all bytes.
static inline bool cache_span(const nexus_kv_cache_t *c, int32_t seq, int32_t batch,
                              bool read, titan_cache_span *span) {
    if (!c || seq <= 0 || batch <= 0 || seq > c->seq_len || batch > c->batch_size ||
        (read && (seq > c->valid_seq || batch > c->valid_batch))) return false;
    titan_cache_layout layout;
    if (!cache_layout(c, &layout) || !c->key_cache || !c->value_cache ||
        (layout.scales && (!c->key_scale || !c->value_scale))) return false;
    *span = (titan_cache_span){
        .row = (size_t)seq * (size_t)c->num_heads * (size_t)c->head_size,
        .pitch = layout.plane / (size_t)c->batch_size,
        .batches = (size_t)batch
    };
    return true;
}
#endif

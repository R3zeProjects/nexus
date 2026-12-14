// Static C ABI: one owner, two independent planes, transactional validation.
#include "nexus-kv-cache.h"
#include "cache-codecs.h"
#include "cache-shape.h"
#include "titan-storage.h"

void nexus_kv_cache_free(nexus_kv_cache_t *cache) {
    if (!cache) return;
    titan_release(cache->value_scale);
    titan_release(cache->key_scale);
    titan_release(cache->value_cache);
    titan_release(cache->key_cache);
    titan_release(cache);
}

nexus_kv_cache_t *nexus_kv_cache_create(int32_t seq, int32_t batch, int32_t heads,
                                        int32_t dim, enum nexus_kv_quant_format mode) {
    const nexus_kv_cache_t requested = {
        .seq_len = seq, .batch_size = batch, .num_heads = heads, .head_size = dim, .quant_format = mode
    };
    titan_cache_layout layout;
    if (!cache_layout(&requested, &layout)) return NULL;
    nexus_kv_cache_t *cache = titan_array(1, sizeof(*cache));
    if (!cache) return NULL;
    *cache = requested;
    cache->size_bytes = 2 * layout.plane + layout.scales;
    cache->original_size_bytes = 2 * layout.cells * sizeof(float);
    cache->key_cache = titan_array(layout.cells, layout.width);
    if (!cache->key_cache) goto fail;
    cache->value_cache = titan_array(layout.cells, layout.width);
    if (!cache->value_cache) goto fail;
    if (layout.scales) {
        cache->key_scale = titan_array((size_t)batch, sizeof(float));
        if (!cache->key_scale) goto fail;
        cache->value_scale = titan_array((size_t)batch, sizeof(float));
        if (!cache->value_scale) goto fail;
    }
    return cache;
fail:
    nexus_kv_cache_free(cache);
    return NULL;
}

static titan_cache_plane plane_at(void *base, float *scales, size_t offset) {
    return (titan_cache_plane){(unsigned char *)base + offset, scales};
}

int nexus_kv_cache_quantize(nexus_kv_cache_t *cache, const float *keys, const float *values,
                            int32_t seq, int32_t batch) {
    titan_cache_span span;
    if (!keys || !values || !cache_span(cache, seq, batch, false, &span)) return -1;
    // Scan both planes completely before changing the first byte. Once
    // validated, all stores are bounded, allocation-free and non-failing.
    for (size_t i = 0; i < span.row * span.batches; ++i) {
        if (!isfinite(keys[i]) || !isfinite(values[i])) return -1;
    }
    for (size_t b = 0; b < span.batches; ++b) {
        const size_t offset = b * span.pitch;
        cache_pack(cache->quant_format, plane_at(cache->key_cache, cache->key_scale, offset),
                   b, keys + b * span.row, span.row);
        cache_pack(cache->quant_format, plane_at(cache->value_cache, cache->value_scale, offset),
                   b, values + b * span.row, span.row);
    }
    cache->valid_seq = seq;
    cache->valid_batch = batch;
    return 0;
}

int nexus_kv_cache_dequantize(nexus_kv_cache_t *cache, float *keys, float *values,
                              int32_t seq, int32_t batch) {
    titan_cache_span span;
    if (!keys || !values || !cache_span(cache, seq, batch, true, &span)) return -1;
    for (size_t b = 0; b < span.batches; ++b) {
        const size_t offset = b * span.pitch;
        cache_unpack(cache->quant_format, plane_at(cache->key_cache, cache->key_scale, offset),
                     b, keys + b * span.row, span.row);
        cache_unpack(cache->quant_format, plane_at(cache->value_cache, cache->value_scale, offset),
                     b, values + b * span.row, span.row);
    }
    return 0;
}

nexus_kv_cache_compression_stats_t nexus_kv_cache_get_compression_stats(nexus_kv_cache_t *cache) {
    if (!cache || !cache->original_size_bytes) return (nexus_kv_cache_compression_stats_t){0};
    return (nexus_kv_cache_compression_stats_t){
        .compressed_bytes = cache->size_bytes,
        .original_bytes = cache->original_size_bytes,
        .compression_ratio = (float)((double)cache->size_bytes / (double)cache->original_size_bytes)
    };
}

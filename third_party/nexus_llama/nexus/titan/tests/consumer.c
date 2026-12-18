// Compiled once as a C11 client and linked independently to each provider.
#include "nexus.h"
#include "nexus-gpu-detect.h"
#include "nexus-integration.h"
#include "nexus-kv-cache.h"
#include "nexus-offload.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "contract:%d: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { COUNT = 17, STEPS = 4096 };
static const uint64_t cap[3] = {4096, 3072, 8192};
static uint32_t seed = UINT32_C(7583951);
static uint64_t signature = UINT64_C(14695981039346656037);
static nexus_offload_manager_t *observed;
static int events, event_id, event_tier;
static uint64_t event_totals[3];

static uint32_t draw(void) {
    seed = seed * UINT32_C(1664525) + UINT32_C(1013904223);
    return seed;
}

static void record(uint64_t value) {
    signature = (signature ^ value) * UINT64_C(1099511628211);
}

static void changed(int32_t id, int tier) {
    CHECK(observed->layers[id].device == tier);
    ++events;
    event_id = id;
    event_tier = tier;
    memcpy(event_totals, observed->used, sizeof(event_totals));
}

struct slot { int tier; uint64_t size; };

static uint64_t accounted(const struct slot slots[COUNT], int skip, int tier) {
    uint64_t total = 0;
    for (int i = 0; i < COUNT; ++i) {
        if (i != skip && slots[i].tier == tier) total += slots[i].size;
    }
    return total;
}

static void ledger(enum nexus_offload_strategy policy) {
    struct slot slots[COUNT];
    for (int i = 0; i < COUNT; ++i) slots[i] = (struct slot){-1, 0};
    nexus_offload_manager_t *m = nexus_offload_create_bytes(COUNT, cap[0], cap[1], cap[2], policy);
    CHECK(m && m->num_layers == COUNT && m->strategy == policy);
    observed = m;
    m->on_placement_changed = changed;
    for (int step = 0; step < STEPS; ++step) {
        int id = (int)(draw() % COUNT);
        int op = (int)(draw() % 6);
        int tier = (int)(draw() % 3);
        struct nexus_layer_info input = {0};
        input.layer_id = id;
        input.size_bytes = 1u + draw() % 1350u;
        input.compute_density = (float)(draw() % 5u) * 0.25f;
        const int before = events;
        const struct slot prev = slots[id];
        int dest = -1;
        if (op < 4) {
            const bool ram = policy == NEXUS_STRATEGY_CONSERVATIVE ||
                 (policy == NEXUS_STRATEGY_BALANCED && input.compute_density <= 0.5f);
            int order[3] = {ram ? 1 : 0, ram ? 0 : 1, 2};
            for (int j = 0; j < 3; ++j) {
                int zone = order[j];
                if (accounted(slots, id, zone) + input.size_bytes <= cap[zone]) {
                    dest = zone;
                    break;
                }
            }
            CHECK(nexus_decide_placement(m, &input) == dest);
            if (dest >= 0) CHECK(input.device == dest);
        } else if (op == 4) {
            if (prev.tier < 0) slots[id].size = input.size_bytes;
            else if (accounted(slots, id, prev.tier) + input.size_bytes <= cap[prev.tier]) dest = prev.tier;
            input.layer_id = (id + 1) % COUNT;
            nexus_update_layer_info(m, id, &input);
            CHECK(input.layer_id == (id + 1) % COUNT);
        } else {
            input.size_bytes = prev.size;
            if (prev.tier >= 0 && accounted(slots, id, tier) + prev.size <= cap[tier]) dest = tier;
            CHECK(nexus_offload_move(m, id, tier) == (dest >= 0 ? 0 : -1));
        }
        if (dest >= 0) slots[id] = (struct slot){dest, input.size_bytes};
        if (dest >= 0 && prev.tier != dest) {
            CHECK(events == before + 1 && event_id == id && event_tier == dest);
            CHECK(!memcmp(event_totals, m->used, sizeof(event_totals)));
        } else CHECK(events == before);
        for (int j = 0; j < COUNT; ++j) {
            CHECK(m->layers[j].layer_id == j && m->layers[j].device == slots[j].tier);
            CHECK(m->layers[j].size_bytes == slots[j].size);
        }
        for (int zone = 0; zone < 3; ++zone) {
            CHECK(m->used[zone] == accounted(slots, -1, zone) && m->used[zone] <= cap[zone]);
            record(m->used[zone]);
        }
        nexus_offload_usage_t usage = nexus_offload_get_usage(m);
        CHECK(usage.vram_used == (float)m->used[0] * 0x1p-30f);
        CHECK(usage.ram_used == (float)m->used[1] * 0x1p-30f);
        CHECK(usage.nvme_used == (float)m->used[2] * 0x1p-30f);
        CHECK(usage.vram_budget == (float)cap[0] * 0x1p-30f);
        CHECK(usage.ram_budget == (float)cap[1] * 0x1p-30f);
        record((uint64_t)(dest + 1));
    }
    nexus_offload_free(m);
    observed = NULL;
}

static void mutable_descriptor(void) {
    nexus_offload_manager_t *m = nexus_offload_create(2, 1, 2, 0, NEXUS_STRATEGY_AGGRESSIVE);
    CHECK(m && m->capacity[0] == (UINT64_C(1) << 30));
    struct nexus_layer_info *layer = &m->layers[0];
    layer->size_bytes = 128;
    CHECK(nexus_decide_placement(m, layer) == 0);
    layer->device = 1;
    layer->size_bytes = 256;
    CHECK(nexus_decide_placement(m, layer) == 0 && m->used[0] == 256 && !m->used[1]);
    CHECK(nexus_offload_move(m, 0, 1) == 0 && !m->used[0] && m->used[1] == 256);
    CHECK(nexus_auto_configure_gpu_layers(m, 0.5f) == 0);
    CHECK(nexus_auto_configure_gpu_layers(m, 1.0f) == 1);
    nexus_offload_free(m);
}

static void callbacks(void) {
    struct nexus_config cfg = {0};
    cfg.vram_budget_gb = 1;
    cfg.ram_budget_gb = 2;
    cfg.total_layers = 3;
    cfg.strategy = NEXUS_STRATEGY_BALANCED;
    nexus_context_t *ctx = nexus_init(&cfg);
    CHECK(ctx && nexus_get_layer(ctx, 1)->device == -1 && !nexus_get_layer(ctx, 3));
    nexus_llama_placement_fn fn = NULL;
    void *owner = NULL;
    CHECK(nexus_integration_bind(ctx, &fn, NULL) == 0 && fn);
    CHECK(nexus_integration_bind(ctx, NULL, &owner) == 0 && owner == ctx);
    CHECK(nexus_integration_bind(ctx, NULL, NULL) == -1);
    CHECK(fn(0, UINT64_C(1) << 30, owner) == 0 && fn(1, 256, owner) == 1);
    CHECK(nexus_update_layer_placement(ctx, 0, 1) == 0);
    nexus_memory_stats_t memory = nexus_get_memory_stats(ctx);
    CHECK(memory.vram_free_gb == 1 && memory.vram_used_gb == 0);
    CHECK(memory.ram_used_gb == 1 + 0x1p-22f && memory.ram_free_gb == 1 - 0x1p-22f);
    nexus_performance_stats_t stats = nexus_get_performance_stats(ctx);
    CHECK(!stats.avg_latency_ms && !stats.avg_tokens_per_sec && !stats.quality_score);
    struct nexus_layer_info row = {0};
    row.layer_id = 2;
    row.size_bytes = 8;
    CHECK(nexus_decide_layer_placement(ctx, &row) == 1);
    CHECK(nexus_integration_init_for_llama(0, 1, 2));
    nexus_llama_placement_fn tls = NULL;
    void *slot = NULL;
    CHECK(nexus_integration_get_llama_callback(&tls, &slot) == 0 && slot != ctx && tls(0, 32, slot) == 1);
    CHECK(nexus_integration_init_for_llama(1, 0, 2));
    CHECK(nexus_integration_get_llama_callback(&tls, &slot) == 0 && tls(0, 32, slot) == 0);
    nexus_integration_free();
    CHECK(fn(1, 128, owner) == 0);
    nexus_free(ctx);
}

static void estimates(void) {
    nexus_gpu_info_t host = nexus_detect_gpu(0);
#ifdef _WIN32
    CHECK(host.device_id == -1 && !strcmp(host.device_name, "CPU") && host.available_memory <= host.total_memory);
#else
    CHECK(host.device_id == -1 && !strcmp(host.device_name, "CPU") && !host.total_memory && !host.available_memory);
#endif
    CHECK(!nexus_profile_optimal_gpu_layers(&host, 9.0f, 20));
    nexus_gpu_info_t gpu = {0};
    memcpy(gpu.device_name, "Mock", 5);
    gpu.device_id = 2;
    gpu.available_memory = UINT64_C(3) << 30;
    gpu.total_memory = UINT64_C(6) << 30;
    gpu.peak_bandwidth_gb_s = 256.0f;
    CHECK(nexus_profile_optimal_gpu_layers(&gpu, 4.0f, 10) == 5);
    CHECK(nexus_profile_optimal_gpu_layers(&gpu, 1.5f, 1) == 1);
    CHECK(nexus_estimate_inference_speed(&gpu, 4, 1, 32768) == 64.0f);
    char text[100], short_text[3] = {'x','y','z'};
    CHECK(nexus_gpu_info_str(&gpu, text, sizeof(text)) == text);
    CHECK(!strcmp(text, "Mock (id=2, cc=0.0, vram=3.0/6.0 GB, bw=256 GB/s)"));
    CHECK(nexus_gpu_info_str(&gpu, short_text, 2) == short_text);
    CHECK(short_text[0] == 'M' && short_text[1] == 0 && short_text[2] == 'z');
}

static void suffixes(void) {
    const uint64_t rows[] = {90, 50, 80, 999, 30};
    const uint64_t experts[] = {20, 10, 10};
    for (uint64_t cap_bytes = 0; cap_bytes <= 256; ++cap_bytes) {
        int32_t first = -1;
        int32_t dense = nexus_gpu_suffix(rows, 3, 4, 0, cap_bytes);
        int32_t moe = nexus_moe_suffix(rows, experts, 3, 4, 0, cap_bytes, &first);
        CHECK(dense >= 0 && dense <= 4 && moe >= 0 && moe <= 4 && first >= 0 && first <= 3);
        if (cap_bytes == 220) CHECK(dense == 1 && moe == 0 && first == 2);
        record((uint64_t)(dense * 100 + moe * 10 + first));
    }
}

static void cache_compat(void) {
    const float k[4] = {1, 0, -1, 0};
    const float v[4] = {0, 1, 0, -1};
    for (int mode = 0; mode <= 3; ++mode) {
        nexus_kv_cache_t *cache = nexus_kv_cache_create(2, 1, 1, 2, (enum nexus_kv_quant_format)mode);
        CHECK(cache && !nexus_kv_cache_quantize(cache, k, v, 2, 1));
        float a[4], b[4];
        CHECK(!nexus_kv_cache_dequantize(cache, a, b, 2, 1));
        CHECK(a[0] > 0.99f && b[3] < -0.99f);
        nexus_kv_cache_compression_stats_t outcome = nexus_kv_cache_get_compression_stats(cache);
        CHECK(outcome.original_bytes == 32 && outcome.compressed_bytes > 0);
        nexus_kv_cache_free(cache);
    }
}

int main(void) {
    ledger(NEXUS_STRATEGY_AGGRESSIVE);
    ledger(NEXUS_STRATEGY_BALANCED);
    ledger(NEXUS_STRATEGY_CONSERVATIVE);
    mutable_descriptor();
    callbacks();
    estimates();
    suffixes();
    cache_compat();
    printf("C ABI decisions=%d callbacks=%d suffixes=257 cache_modes=4 ledger=%016" PRIx64 "\n",
           3 * STEPS, events, signature);
    return 0;
}

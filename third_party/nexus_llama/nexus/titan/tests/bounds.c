// Candidate-only negative cases. No adverse inputs are sent to the stock library.
#include "nexus.h"
#include "nexus-gpu-detect.h"
#include "nexus-integration.h"
#include "nexus-offload.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks;
#define CHECK(x) do { ++checks; if (!(x)) { fprintf(stderr, "bounds:%d: %s\n", __LINE__, #x); exit(1); } } while (0)
static int notifications;

static void on_change(int32_t id, int device) {
    CHECK(id >= 0 && id < 2 && device >= 0 && device < 3);
    ++notifications;
}

static void budgets(void) {
    const enum nexus_offload_strategy policy = NEXUS_STRATEGY_BALANCED;
    const float bad[] = {-1.0f, NAN, -INFINITY, INFINITY, 0x1p34f, FLT_MAX};
    CHECK(!nexus_offload_create_bytes(0, 0, 0, 0, policy));
    CHECK(!nexus_offload_create_bytes(-1, 0, 0, 0, policy));
    CHECK(!nexus_offload_create_bytes(1, 0, 0, 0, (enum nexus_offload_strategy)3));
    nexus_offload_manager_t *plan = nexus_offload_create(2, nextafterf(0x1p34f, 0), 0x1p-30f, 0x1p-31f, policy);
    CHECK(plan && plan->capacity[0] == UINT64_MAX - ((UINT64_C(1) << 40) - 1));
    CHECK(plan->capacity[1] == 1 && !plan->capacity[2]);
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        CHECK(!nexus_offload_create(1, bad[i], 1, 1, policy));
        CHECK(!nexus_offload_create(1, 1, bad[i], 1, policy));
        CHECK(!nexus_offload_create(1, 1, 1, bad[i], policy));
        CHECK(nexus_auto_configure_gpu_layers(plan, bad[i]) == 0);
    }
    nexus_offload_free(plan);
    plan = nexus_offload_create_bytes(2, UINT64_MAX, 0, 0, policy);
    CHECK(plan);
    plan->on_placement_changed = on_change;
    struct nexus_layer_info item = {.layer_id = 0, .size_bytes = UINT64_MAX - 1};
    CHECK(nexus_decide_placement(plan, &item) == 0 && notifications == 1);
    item.size_bytes = UINT64_MAX;
    CHECK(nexus_decide_placement(plan, &item) == 0 && notifications == 1 && plan->used[0] == UINT64_MAX);
    struct nexus_layer_info extra = {.layer_id = 1, .size_bytes = 1, .device = -1};
    CHECK(nexus_decide_placement(plan, &extra) == -1 && extra.device == -1 && notifications == 1);
    CHECK(plan->used[0] == UINT64_MAX && plan->layers[1].device == -1 && !plan->layers[1].size_bytes);
    CHECK(nexus_offload_move(plan, 0, 1) == -1 && !plan->used[1] && notifications == 1);
    CHECK(nexus_offload_move(plan, 1, 0) == -1 && nexus_offload_move(plan, 0, -1) == -1);
    CHECK(nexus_offload_move(plan, -1, 2) == -1 && nexus_offload_move(plan, 0, 3) == -1);
    CHECK(nexus_decide_placement(plan, NULL) == -1 && nexus_decide_placement(NULL, &item) == -1);
    item.layer_id = 2;
    CHECK(nexus_decide_placement(plan, &item) == -1);
    nexus_update_layer_info(plan, -1, &item);
    nexus_update_layer_info(plan, 0, NULL);
    CHECK(plan->used[0] == UINT64_MAX && notifications == 1);
    item.layer_id = 0;
    item.size_bytes = UINT64_MAX - 1;
    CHECK(nexus_decide_placement(plan, &item) == 0);
    CHECK(nexus_decide_placement(plan, &extra) == 0 && plan->used[0] == UINT64_MAX);
    item.size_bytes = UINT64_MAX;
    nexus_update_layer_info(plan, 0, &item);
    CHECK(plan->layers[0].size_bytes == UINT64_MAX - 1 && plan->used[0] == UINT64_MAX);
    nexus_offload_free(plan);
    nexus_offload_free(NULL);
    CHECK(nexus_offload_get_usage(NULL).ram_budget == 0);
}

static void suffix(void) {
    const uint64_t full[] = {UINT64_MAX, UINT64_MAX};
    const uint64_t tiny[] = {1, 1};
    int32_t first = -77;
    CHECK(nexus_gpu_suffix(NULL, 0, 0, 0, 0) == -1);
    CHECK(nexus_gpu_suffix(tiny, INT32_MAX, INT32_MAX, 0, UINT64_MAX) == -1);
    CHECK(nexus_gpu_suffix(tiny, 1, 0, 0, 0) == -1);
    CHECK(nexus_gpu_suffix(tiny, 1, 1, -1, 0) == -1);
    CHECK(nexus_gpu_suffix(tiny, 0, 1, 0, 1) == 0);
    CHECK(nexus_gpu_suffix(full, 1, 1, 0, UINT64_MAX) == 1);
    CHECK(nexus_gpu_suffix(full, 1, 1, 0, UINT64_MAX - 1) == 2);
    CHECK(nexus_moe_suffix(full, NULL, 1, 1, 0, 1, &first) == -1 && first == -77);
    CHECK(nexus_moe_suffix(full, tiny, 1, 1, 0, 1, NULL) == -1);
    CHECK(nexus_moe_suffix(full, tiny, INT32_MAX, INT32_MAX, 0, 1, &first) == -1);
    CHECK(nexus_moe_suffix(full, tiny, 1, 1, 0, UINT64_MAX, &first) == 1 && first == 1);
    CHECK(nexus_moe_suffix(tiny, tiny, 1, 1, 0, 2, &first) == -1 && first == 1);
    CHECK(nexus_moe_suffix(tiny, full, 1, 1, 0, 0, &first) == 2 && first == 1);
}

static void ownership(void) {
    struct nexus_config cfg = {.strategy = -1, .total_layers = 1};
    CHECK(nexus_init(NULL) == NULL && !nexus_init(&cfg));
    cfg.strategy = 3;
    CHECK(!nexus_init(&cfg));
    CHECK(!nexus_get_layer(NULL, 0) && !nexus_get_memory_stats(NULL).vram_free_gb);
    CHECK(nexus_get_performance_stats(NULL).quality_score == 0);
    CHECK(nexus_update_layer_placement(NULL, 0, 0) == -1 && nexus_decide_layer_placement(NULL, NULL) == -1);
    nexus_free(NULL);
    nexus_context_t *owner = nexus_integration_init_for_llama(1, 1, 2);
    CHECK(owner);
    nexus_llama_placement_fn fn = NULL;
    void *data = NULL;
    CHECK(!nexus_integration_get_llama_callback(&fn, &data) && data == owner && fn);
    CHECK(fn(0, 0, owner) == -1 && fn(0, 8, NULL) == -1 && fn(-1, 8, owner) == -1);
    CHECK(!nexus_integration_init_for_llama(NAN, 1, 2));
    CHECK(!nexus_integration_get_llama_callback(&fn, &data) && data == owner && fn(0, 2, data) == 0);
    nexus_integration_free();
    nexus_integration_free();
    CHECK(nexus_integration_get_llama_callback(&fn, &data) == -1 && !fn && !data);
}

static void estimates(void) {
    nexus_gpu_info_t gpu = {.device_id = 0, .available_memory = UINT64_MAX, .peak_bandwidth_gb_s = 32};
    CHECK(nexus_profile_optimal_gpu_layers(&gpu, 0x1p34f, INT32_MAX) == INT32_MAX);
    CHECK(!nexus_profile_optimal_gpu_layers(&gpu, NAN, 10));
    CHECK(!nexus_profile_optimal_gpu_layers(&gpu, INFINITY, 10));
    CHECK(!nexus_profile_optimal_gpu_layers(NULL, 1, 1));
    CHECK(!nexus_estimate_inference_speed(&gpu, 1, 1, -1));
    CHECK(!nexus_estimate_inference_speed(NULL, 1, 1, 1));
    gpu.peak_bandwidth_gb_s = FLT_MAX;
    CHECK(!nexus_estimate_inference_speed(&gpu, 1, 1, 1));
    gpu.peak_bandwidth_gb_s = NAN;
    CHECK(!nexus_estimate_inference_speed(&gpu, 2, 1, 1));
    char buf[2] = {'x', 'x'};
    CHECK(nexus_gpu_info_str(NULL, buf, 2) == buf && buf[0] == 'x');
    CHECK(nexus_gpu_info_str(&gpu, NULL, 2) == NULL);
    CHECK(nexus_gpu_info_str(&gpu, buf, 0) == buf && buf[0] == 'x');
    CHECK(nexus_gpu_info_str(&gpu, buf, 1) == buf && buf[0] == 0 && buf[1] == 'x');
}

int main(void) {
    budgets();
    suffix();
    ownership();
    estimates();
    printf("candidate boundary checks=%d PASS\n", checks);
    return 0;
}

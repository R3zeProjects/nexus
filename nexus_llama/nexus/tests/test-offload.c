#include "nexus.h"
#include "nexus-offload.h"
#include "nexus-gpu-detect.h"
#include "nexus-integration.h"
#include <stdio.h>
#include <string.h>

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); failures++; } else { printf("ok:   %s\n", msg); } } while (0)

int main(void) {
    // Offload manager placement: aggressive fills GPU, then RAM, then NVMe
    nexus_offload_manager_t* m = nexus_offload_create(4, 1.0f, 1.0f, 4.0f, NEXUS_STRATEGY_AGGRESSIVE);
    CHECK(m != NULL, "offload manager created");
    if (!m) return 1;

    const uint64_t gb = 1024ULL * 1024ULL * 1024ULL;
    struct nexus_layer_info l = {0};
    l.size_bytes = gb;
    l.layer_id = 0;
    CHECK(nexus_decide_placement(m, &l) == NEXUS_DEVICE_GPU, "layer 0 -> GPU");
    l.layer_id = 1;
    CHECK(nexus_decide_placement(m, &l) == NEXUS_DEVICE_CPU_RAM, "layer 1 -> CPU RAM");
    l.layer_id = 2;
    CHECK(nexus_decide_placement(m, &l) == NEXUS_DEVICE_NVME, "layer 2 -> NVMe");

    CHECK(nexus_auto_configure_gpu_layers(m, 3.0f) == 1, "measured 1 GiB layers respect the configured 1 GiB budget");
    CHECK(nexus_decide_placement(NULL, &l) == -1, "NULL manager rejected");
    CHECK(nexus_decide_placement(m, &l) == NEXUS_DEVICE_NVME && m->used[2] == gb, "repeat does not double-charge");
    CHECK(nexus_offload_move(m, 1, 0) == -1 && m->used[1] == gb, "failed move is atomic");
    CHECK(nexus_offload_move(m, 1, 2) == 0 && !m->used[1] && m->used[2] == 2*gb, "move transfers charge");
    l.layer_id = 3; l.size_bytes = 2*gb + 1;
    CHECK(nexus_decide_placement(m, &l) == -1 && m->used[2] == 2*gb, "NVMe is bounded too");
    l.layer_id = 2; l.size_bytes = 99;
    CHECK(nexus_decide_placement(m, &l) == 1 && m->used[1] == 99 && m->used[2] == gb, "resize and migrate");
    CHECK(nexus_auto_configure_gpu_layers(m, 0.2f) == 0, "no forced GPU placement");
    nexus_offload_free(m);
    m = nexus_offload_create_bytes(2, gb, 0, 0, NEXUS_STRATEGY_BALANCED);
    l.layer_id = 0; l.size_bytes = gb;
    CHECK(nexus_decide_placement(m, &l) == 0, "balanced fallback to available GPU");
    l.layer_id = 1; l.size_bytes = 1;
    CHECK(nexus_decide_placement(m, &l) == -1, "one byte over budget rejected");
    l.layer_id = -1;
    CHECK(nexus_decide_placement(m, &l) == -1, "invalid index rejected");
    nexus_offload_free(m);

    // GPU detection must not crash without CUDA
    nexus_gpu_info_t g = nexus_detect_gpu(0);
    char buf[256];
    printf("gpu: %s\n", nexus_gpu_info_str(&g, buf, sizeof(buf)));
    CHECK(g.device_name[0] != '\0', "gpu info has a device name");
    CHECK(nexus_profile_optimal_gpu_layers(&g, 3.0f, 40) >= 0, "layer profile non-negative");

    // Context lifecycle
    struct nexus_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vram_budget_gb = 3.0f;
    cfg.ram_budget_gb = 8.0f;
    cfg.nvme_budget_gb = 16.0f;
    cfg.strategy = 1;
    cfg.total_layers = 8;
    nexus_context_t* ctx = nexus_init(&cfg);
    CHECK(ctx != NULL, "nexus_init succeeds");
    if (ctx) {
        CHECK(nexus_get_layer(ctx, 0) != NULL, "get layer 0");
        CHECK(nexus_get_layer(ctx, 99) == NULL, "out-of-range layer rejected");
        nexus_free(ctx);
    }

    nexus_llama_placement_fn placement = NULL;
    void* opaque = NULL;
    CHECK(nexus_integration_get_llama_callback(&placement, &opaque) == -1, "callback requires an active context");
    ctx = nexus_integration_init_for_llama(1.0f, 2.0f, 2);
    CHECK(ctx != NULL, "callback context initializes");
    if (ctx) {
        int rc = nexus_integration_get_llama_callback(&placement, &opaque);
        CHECK(rc == 0 && placement != NULL && opaque == ctx, "typed callback and context are returned");
        if (placement) {
            CHECK(placement(0, gb, opaque) == NEXUS_DEVICE_GPU, "callback assigns layer within GPU budget");
            CHECK(placement(1, gb, opaque) == NEXUS_DEVICE_CPU_RAM, "callback spills next layer to RAM");
        }
        nexus_context_t * other = nexus_init(&cfg);
        void * data2 = NULL;
        nexus_llama_placement_fn fn2 = NULL;
        CHECK(nexus_integration_bind(other, &fn2, &data2) == 0 && data2 != opaque, "independent context");
        if (fn2) {
            CHECK(fn2(0, gb, data2) == 0, "loads do not share memory limits");
            CHECK(fn2(1, 0, data2) == -1, "reject unmeasured layer");
        }
        CHECK(nexus_integration_init_for_llama(-1, 0, 0) == NULL, "invalid replacement");
        CHECK(nexus_integration_get_llama_callback(&placement, &opaque) == 0 && opaque == ctx,
              "failed replacement does not discard the live plan");
        nexus_integration_free();
        CHECK(nexus_integration_get_llama_callback(&placement, &opaque) == -1 && !placement && !opaque,
              "free clears legacy handles");
        if (fn2) CHECK(fn2(1, gb, data2) == 0, "caller-owned context survives legacy cleanup");
        nexus_free(other);
    }

    printf(failures ? "\n%d FAILED\n" : "\nALL PASSED\n", failures);
    return failures ? 1 : 0;
}

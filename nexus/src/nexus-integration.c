#include "nexus-integration.h"
#include "nexus-offload.h"

// Legacy API: one owned context per loading thread, explicitly freed by its
// owner. Prefer nexus_integration_bind for simultaneous model loads.
#if defined(_MSC_VER)
static __declspec(thread) nexus_context_t * legacy_context;
#else
static _Thread_local nexus_context_t * legacy_context;
#endif

static int place(int32_t id, uint64_t bytes, void * context) {
    if (!context || !bytes) return -1;
    struct nexus_layer_info info = {0};
    info.layer_id = id;
    info.size_bytes = bytes;
    info.compute_density = 1.0f;
    return nexus_decide_layer_placement((nexus_context_t *)context, &info);
}

int nexus_integration_bind(nexus_context_t * ctx, nexus_llama_placement_fn * fn, void ** data) {
    if (fn) *fn = ctx ? place : NULL;
    if (data) *data = ctx;
    return ctx && (fn || data) ? 0 : -1;
}

nexus_context_t * nexus_integration_init_for_llama(float gpu, float ram, int32_t layers) {
    struct nexus_config cfg = {0};
    cfg.vram_budget_gb = gpu;
    cfg.ram_budget_gb = ram;
    cfg.strategy = NEXUS_STRATEGY_BALANCED;
    cfg.total_layers = layers;
    cfg.enable_nexus_callbacks = true;
    nexus_context_t * next = nexus_init(&cfg);
    if (!next) return NULL;
    nexus_free(legacy_context);
    legacy_context = next;
    return next;
}

int nexus_integration_get_llama_callback(nexus_llama_placement_fn * fn, void ** data) {
    return nexus_integration_bind(legacy_context, fn, data);
}

void nexus_integration_free(void) {
    nexus_free(legacy_context);
    legacy_context = NULL;
}

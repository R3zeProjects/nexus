#include "nexus-integration.h"
#include "nexus-offload.h"

// Only the convenience path owns a thread-local context. Independent bindings
// borrow their caller's context and must not extend or shorten its lifetime.
#ifdef _MSC_VER
static __declspec(thread) nexus_context_t *local_owner;
#else
static _Thread_local nexus_context_t *local_owner;
#endif

static int submit(int32_t id, uint64_t bytes, void *owner) {
    if (!owner || !bytes) return -1;
    struct nexus_layer_info layer = {.layer_id = id, .size_bytes = bytes, .compute_density = 1.0f};
    return nexus_decide_layer_placement(owner, &layer);
}

int nexus_integration_bind(nexus_context_t *ctx, nexus_llama_placement_fn *fn, void **data) {
    if (data) *data = ctx;
    if (fn) *fn = ctx ? submit : NULL;
    return ctx && (fn || data) ? 0 : -1;
}

static void install(nexus_context_t *replacement) {
    nexus_context_t *retired = local_owner;
    local_owner = replacement;
    nexus_free(retired);
}

nexus_context_t *nexus_integration_init_for_llama(float gpu, float ram, int32_t layers) {
    struct nexus_config cfg = {
        .vram_budget_gb = gpu, .ram_budget_gb = ram, .strategy = NEXUS_STRATEGY_BALANCED,
        .total_layers = layers, .enable_nexus_callbacks = true
    };
    nexus_context_t *owner = nexus_init(&cfg);
    if (owner) install(owner);
    return owner;
}

int nexus_integration_get_llama_callback(nexus_llama_placement_fn *fn, void **data) {
    return nexus_integration_bind(local_owner, fn, data);
}

void nexus_integration_free(void) {
    install(NULL);
}

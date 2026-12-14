#include "nexus-offload.h"
#include "titan-storage.h"

// No generation backend is attached to this API. Its legacy performance
// fields stay zero rather than reporting estimates as observed throughput.
struct nexus_context {
    nexus_offload_manager_t *owner;
};

nexus_context_t *nexus_init(struct nexus_config *config) {
    if (!config || config->strategy < 0 || config->strategy > 2 || config->total_layers <= 0) return NULL;
    nexus_context_t *context = titan_array(1, sizeof(*context));
    if (!context) return NULL;
    context->owner = nexus_offload_create(config->total_layers, config->vram_budget_gb, config->ram_budget_gb,
                                         config->nvme_budget_gb, (enum nexus_offload_strategy)config->strategy);
    if (!context->owner) {
        titan_release(context);
        return NULL;
    }
    context->owner->optimize_for = config->optimize_for;
    return context;
}

struct nexus_layer_info *nexus_get_layer(nexus_context_t *context, int32_t id) {
    if (!context || id < 0 || id >= context->owner->num_layers) return NULL;
    return context->owner->layers + id;
}

int nexus_decide_layer_placement(nexus_context_t *context, struct nexus_layer_info *layer) {
    return context ? nexus_decide_placement(context->owner, layer) : -1;
}

int nexus_update_layer_placement(nexus_context_t *context, int32_t id, int device) {
    return context ? nexus_offload_move(context->owner, id, device) : -1;
}

nexus_memory_stats_t nexus_get_memory_stats(nexus_context_t *context) {
    if (!context) return (nexus_memory_stats_t){0};
    const nexus_offload_manager_t *plan = context->owner;
    return (nexus_memory_stats_t){
        .vram_used_gb = titan_gib(plan->used[0]),
        .vram_free_gb = titan_gib(plan->capacity[0] - plan->used[0]),
        .ram_used_gb = titan_gib(plan->used[1]),
        .ram_free_gb = titan_gib(plan->capacity[1] - plan->used[1])
    };
}

nexus_performance_stats_t nexus_get_performance_stats(nexus_context_t *context) {
    (void)context;
    return (nexus_performance_stats_t){0};
}

void nexus_free(nexus_context_t *context) {
    if (!context) return;
    nexus_offload_free(context->owner);
    titan_release(context);
}

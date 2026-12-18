#include "nexus.h"
#include "nexus-offload.h"
#include <stdlib.h>

struct nexus_context {
    nexus_offload_manager_t * plan;
    nexus_performance_stats_t stats;
};

nexus_context_t * nexus_init(struct nexus_config * cfg) {
    if (!cfg) return NULL;
    nexus_context_t * ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->plan = nexus_offload_create(cfg->total_layers, cfg->vram_budget_gb,
        cfg->ram_budget_gb, cfg->nvme_budget_gb, (enum nexus_offload_strategy) cfg->strategy);
    if (!ctx->plan) {
        free(ctx);
        return NULL;
    }
    ctx->plan->optimize_for = cfg->optimize_for;
    return ctx;
}

struct nexus_layer_info * nexus_get_layer(nexus_context_t * ctx, int32_t layer) {
    return ctx && layer >= 0 && layer < ctx->plan->num_layers ? &ctx->plan->layers[layer] : NULL;
}

int nexus_decide_layer_placement(nexus_context_t * ctx, struct nexus_layer_info * layer) {
    return ctx ? nexus_decide_placement(ctx->plan, layer) : -1;
}

int nexus_update_layer_placement(nexus_context_t * ctx, int32_t layer, int device) {
    return ctx ? nexus_offload_move(ctx->plan, layer, device) : -1;
}

nexus_memory_stats_t nexus_get_memory_stats(nexus_context_t * ctx) {
    nexus_memory_stats_t result = {0};
    if (ctx) {
        nexus_offload_manager_t * m = ctx->plan;
        result.vram_used_gb = m->vram_used_gb;
        result.ram_used_gb = m->ram_used_gb;
        result.vram_free_gb = (float) ((m->capacity[0] - m->used[0]) / 1073741824.0);
        result.ram_free_gb = (float) ((m->capacity[1] - m->used[1]) / 1073741824.0);
    }
    return result;
}

nexus_performance_stats_t nexus_get_performance_stats(nexus_context_t * ctx) {
    nexus_performance_stats_t empty = {0};
    return ctx ? ctx->stats : empty;
}

void nexus_free(nexus_context_t * ctx) {
    if (ctx) nexus_offload_free(ctx->plan);
    free(ctx);
}

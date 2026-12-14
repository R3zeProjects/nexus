// Exact placement accounting. Descriptors may be edited by their owner;
// committed charges therefore must not be reconstructed from descriptor fields.
#include "nexus-offload.h"
#include "titan-storage.h"

#include <math.h>

struct nexus_charge {
    uint64_t bytes;
    int device;
};

static bool slot_valid(const nexus_offload_manager_t *plan, int32_t id) {
    return plan && id >= 0 && id < plan->num_layers && plan->layers && plan->charges;
}

static bool byte_limit(float gib, uint64_t *result) {
    if (!isfinite(gib) || gib < 0 || gib >= 0x1p34f) return false;
    *result = (uint64_t)((double)gib * 0x1p30);
    return true;
}

void nexus_offload_free(nexus_offload_manager_t *plan) {
    if (plan) {
        titan_release(plan->charges);
        titan_release(plan->layers);
        titan_release(plan);
    }
}

nexus_offload_manager_t *nexus_offload_create_bytes(int32_t count, uint64_t gpu, uint64_t ram,
                                                    uint64_t disk, enum nexus_offload_strategy policy) {
    if (count < 1 || (unsigned)policy > NEXUS_STRATEGY_CONSERVATIVE) return NULL;
    nexus_offload_manager_t *plan = titan_array(1, sizeof(*plan));
    if (!plan) return NULL;
    plan->layers = titan_array((size_t)count, sizeof(*plan->layers));
    if (plan->layers) plan->charges = titan_array((size_t)count, sizeof(*plan->charges));
    if (!plan->layers || !plan->charges) {
        nexus_offload_free(plan);
        return NULL;
    }

    plan->strategy = policy;
    plan->num_layers = count;
    plan->capacity[NEXUS_DEVICE_GPU] = gpu;
    plan->capacity[NEXUS_DEVICE_CPU_RAM] = ram;
    plan->capacity[NEXUS_DEVICE_NVME] = disk;
    plan->vram_budget_gb = titan_gib(gpu);
    plan->ram_budget_gb = titan_gib(ram);
    plan->nvme_budget_gb = titan_gib(disk);
    for (int32_t id = 0; id < count; ++id) {
        plan->layers[id] = (struct nexus_layer_info){.layer_id = id, .device = -1, .compute_density = 1.0f};
        plan->charges[id].device = -1;
    }
    return plan;
}

nexus_offload_manager_t *nexus_offload_create(int32_t count, float gpu, float ram, float disk,
                                              enum nexus_offload_strategy policy) {
    uint64_t bytes[3];
    if (!byte_limit(gpu, bytes) || !byte_limit(ram, bytes + 1) || !byte_limit(disk, bytes + 2)) return NULL;
    return nexus_offload_create_bytes(count, bytes[0], bytes[1], bytes[2], policy);
}

// A replacement is a transaction. No writes or notification until all charges
// fit. The caller can pass a descriptor borrowed from this very plan.
static bool commit(nexus_offload_manager_t *plan, struct nexus_layer_info *request, int tier) {
    if (!request || !slot_valid(plan, request->layer_id) || tier < 0 || tier > 2) return false;
    const int32_t id = request->layer_id;
    const struct nexus_charge old = plan->charges[id];
    uint64_t next[3] = {plan->used[0], plan->used[1], plan->used[2]};
    if (old.device < -1 || old.device > 2) return false;
    if (old.device >= 0) {
        if (old.bytes > next[old.device]) return false;
        next[old.device] -= old.bytes;
    }
    if (next[tier] > plan->capacity[tier] || request->size_bytes > plan->capacity[tier] - next[tier])
        return false;
    next[tier] += request->size_bytes;

    plan->charges[id] = (struct nexus_charge){request->size_bytes, tier};
    for (int zone = 0; zone < 3; ++zone) plan->used[zone] = next[zone];
    plan->vram_used_gb = titan_gib(next[0]);
    plan->ram_used_gb = titan_gib(next[1]);
    plan->nvme_used_gb = titan_gib(next[2]);
    request->device = tier;
    plan->layers[id] = *request;
    if (tier != old.device && plan->on_placement_changed) plan->on_placement_changed(id, tier);
    return true;
}

int nexus_decide_placement(nexus_offload_manager_t *plan, struct nexus_layer_info *request) {
    if (!request || !slot_valid(plan, request->layer_id)) return -1;
    const int first = plan->strategy == NEXUS_STRATEGY_CONSERVATIVE ||
        (plan->strategy == NEXUS_STRATEGY_BALANCED && request->compute_density <= 0.5f);
    const int route[3] = { first, 1 - first, NEXUS_DEVICE_NVME };
    for (int i = 0; i < 3; ++i) {
        const int zone = route[i];
        if (plan->capacity[zone] && commit(plan, request, zone)) return zone;
    }
    return -1;
}

int nexus_offload_move(nexus_offload_manager_t *plan, int32_t id, int target) {
    if (!slot_valid(plan, id) || plan->charges[id].device < 0 || plan->layers[id].layer_id != id) return -1;
    return commit(plan, &plan->layers[id], target) ? 0 : -1;
}

void nexus_update_layer_info(nexus_offload_manager_t *plan, int32_t id, struct nexus_layer_info *info) {
    if (!info || !slot_valid(plan, id)) return;
    struct nexus_layer_info copy = *info;
    copy.layer_id = id;
    copy.device = plan->charges[id].device;
    if (copy.device == -1) plan->layers[id] = copy;
    else (void)commit(plan, &copy, copy.device);
}

int32_t nexus_auto_configure_gpu_layers(nexus_offload_manager_t *plan, float detected) {
    const uint64_t margin = UINT64_C(1) << 29;
    uint64_t remaining;
    if (!plan || !byte_limit(detected, &remaining) || remaining <= margin) return 0;
    remaining -= margin;
    if (remaining > plan->capacity[0]) remaining = plan->capacity[0];
    int32_t selected = 0;
    for (int32_t i = 0; i < plan->num_layers; ++i) {
        const uint64_t bytes = plan->layers[i].size_bytes;
        if (bytes == 0 || bytes > remaining) continue;
        remaining -= bytes;
        ++selected;
    }
    return selected;
}

nexus_offload_usage_t nexus_offload_get_usage(nexus_offload_manager_t *plan) {
    if (!plan) return (nexus_offload_usage_t){0};
    return (nexus_offload_usage_t){
        .vram_used = plan->vram_used_gb, .vram_budget = plan->vram_budget_gb,
        .ram_used = plan->ram_used_gb, .ram_budget = plan->ram_budget_gb,
        .nvme_used = plan->nvme_used_gb
    };
}

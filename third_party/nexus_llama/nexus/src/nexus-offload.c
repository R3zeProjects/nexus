#include "nexus-offload.h"
#include <math.h>
#include <stdlib.h>

// The ledger is separate from layers[]: legacy callers can mutate the latter
// (including its size/device) before requesting a replacement.
struct nexus_charge {
    uint64_t bytes;
    int device;
};

static const double gib = 1073741824.0;

static bool valid_layer(const nexus_offload_manager_t * m, int32_t id) {
    return m && id >= 0 && id < m->num_layers;
}

static bool to_bytes(float gb, uint64_t * value) {
    if (!isfinite(gb) || gb < 0 || (double) gb * gib >= 18446744073709551616.0) return false;
    *value = (uint64_t) ((double) gb * gib);
    return true;
}

nexus_offload_manager_t * nexus_offload_create_bytes(int32_t n, uint64_t gpu, uint64_t ram,
                                                     uint64_t disk, enum nexus_offload_strategy strategy) {
    if (n <= 0 || strategy < NEXUS_STRATEGY_AGGRESSIVE || strategy > NEXUS_STRATEGY_CONSERVATIVE) return NULL;
    nexus_offload_manager_t * m = calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->layers = calloc((size_t) n, sizeof(*m->layers));
    m->charges = calloc((size_t) n, sizeof(*m->charges));
    if (!m->layers || !m->charges) {
        nexus_offload_free(m);
        return NULL;
    }
    m->num_layers = n;
    m->strategy = strategy;
    m->capacity[0] = gpu;
    m->capacity[1] = ram;
    m->capacity[2] = disk;
    m->vram_budget_gb = (float) (gpu / gib);
    m->ram_budget_gb = (float) (ram / gib);
    m->nvme_budget_gb = (float) (disk / gib);
    for (int32_t i = 0; i < n; ++i) {
        m->layers[i].layer_id = i;
        m->layers[i].device = m->charges[i].device = -1;
        m->layers[i].compute_density = 1.0f;
    }
    return m;
}

nexus_offload_manager_t * nexus_offload_create(int32_t n, float gpu, float ram, float nvme,
                                               enum nexus_offload_strategy strategy) {
    uint64_t g, r, d;
    if (!to_bytes(gpu, &g) || !to_bytes(ram, &r) || !to_bytes(nvme, &d)) return NULL;
    return nexus_offload_create_bytes(n, g, r, d, strategy);
}

// A failed replacement leaves every byte and descriptor unchanged.
static int put(nexus_offload_manager_t * m, struct nexus_layer_info * info, int target) {
    if (!info || !valid_layer(m, info->layer_id) || target < 0 || target > 2) return -1;
    const int32_t id = info->layer_id;
    struct nexus_charge * old = &m->charges[id];
    const uint64_t credit = old->device == target ? old->bytes : 0;
    if (info->size_bytes > m->capacity[target] - (m->used[target] - credit)) return -1;
    bool changed = old->device != target;
    if (old->device >= 0) m->used[old->device] -= old->bytes;
    m->used[target] += info->size_bytes;
    old->bytes = info->size_bytes;
    old->device = target;
    info->device = target;
    m->layers[id] = *info;
    m->vram_used_gb = (float) (m->used[0] / gib);
    m->ram_used_gb = (float) (m->used[1] / gib);
    m->nvme_used_gb = (float) (m->used[2] / gib);
    if (changed && m->on_placement_changed) m->on_placement_changed(id, target);
    return target;
}

int nexus_offload_move(nexus_offload_manager_t * m, int32_t id, int target) {
    if (!valid_layer(m, id) || m->charges[id].device < 0) return -1;
    return put(m, &m->layers[id], target) < 0 ? -1 : 0;
}

int32_t nexus_gpu_suffix(const uint64_t * sizes, int32_t active, int32_t output,
                         int32_t eligible, uint64_t capacity) {
    if (!sizes || active < 0 || output < active || eligible < 0 || active == INT32_MAX) return -1;
    if (eligible > output || !sizes[output] || sizes[output] > capacity) return active + 1;
    capacity -= sizes[output];
    int32_t first = active;
    while (first > eligible && sizes[first - 1] && sizes[first - 1] <= capacity) {
        capacity -= sizes[--first];
    }
    return first;
}

int32_t nexus_moe_suffix(const uint64_t * total, const uint64_t * experts, int32_t active,
                         int32_t output, int32_t eligible, uint64_t budget, int32_t * first_expert) {
    if (!total || !experts || !first_expert || active <= 0 || output < active ||
        eligible < 0 || active == INT32_MAX) return -1;
    *first_expert = active;
    if (eligible > output || !total[output] || total[output] > budget) return active + 1;
    budget -= total[output];
    int32_t first = active;
    while (first > eligible) {
        const int32_t i = first - 1;
        if (!experts[i] || experts[i] >= total[i]) return -1;
        const uint64_t dense = total[i] - experts[i];
        if (dense > budget) break;
        budget -= dense;
        first--;
    }
    while (*first_expert > first && experts[*first_expert - 1] <= budget) {
        budget -= experts[--*first_expert];
    }
    return first;
}

int nexus_decide_placement(nexus_offload_manager_t * m, struct nexus_layer_info * info) {
    if (!info || !valid_layer(m, info->layer_id)) return -1;
    bool cpu_first = m->strategy == NEXUS_STRATEGY_CONSERVATIVE ||
        (m->strategy == NEXUS_STRATEGY_BALANCED && info->compute_density <= 0.5f);
    const int preference[] = { cpu_first ? 1 : 0, cpu_first ? 0 : 1, 2 };
    for (size_t i = 0; i < 3; ++i) {
        if (m->capacity[preference[i]] && put(m, info, preference[i]) >= 0) return preference[i];
    }
    return -1;
}

int32_t nexus_auto_configure_gpu_layers(nexus_offload_manager_t * m, float detected) {
    uint64_t available;
    if (!m || !to_bytes(detected, &available) || available <= (1ULL << 29)) return 0;
    available -= 1ULL << 29; // leave 512 MiB for scratch space
    if (available > m->capacity[0]) available = m->capacity[0];
    int32_t count = 0;
    for (int32_t i = 0; i < m->num_layers; ++i) {
        uint64_t size = m->layers[i].size_bytes;
        if (size && size <= available) {
            available -= size;
            ++count;
        }
    }
    return count; // Unknown sizes are never guessed.
}

void nexus_update_layer_info(nexus_offload_manager_t * m, int32_t id, struct nexus_layer_info * info) {
    if (!valid_layer(m, id) || !info) return;
    struct nexus_layer_info tmp = *info;
    tmp.layer_id = id;
    tmp.device = m->charges[id].device;
    if (tmp.device < 0) m->layers[id] = tmp;
    else (void) put(m, &tmp, tmp.device);
}

nexus_offload_usage_t nexus_offload_get_usage(nexus_offload_manager_t * m) {
    nexus_offload_usage_t result = {0};
    if (m) {
        result.vram_used = m->vram_used_gb;
        result.vram_budget = m->vram_budget_gb;
        result.ram_used = m->ram_used_gb;
        result.ram_budget = m->ram_budget_gb;
        result.nvme_used = m->nvme_used_gb;
    }
    return result;
}

void nexus_offload_free(nexus_offload_manager_t * m) {
    if (!m) return;
    free(m->layers);
    free(m->charges);
    free(m);
}

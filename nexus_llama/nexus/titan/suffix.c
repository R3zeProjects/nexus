// The embedding input and optional inactive blocks are not charged to the tail.
#include "nexus-offload.h"

static bool geometry_ok(int32_t active, int32_t output, int32_t earliest) {
    return active >= 0 && active < INT32_MAX && output >= active && earliest >= 0;
}

static bool reserve(uint64_t *remaining, uint64_t bytes) {
    if (!bytes || *remaining < bytes) return false;
    *remaining -= bytes;
    return true;
}

int32_t nexus_gpu_suffix(const uint64_t *size, int32_t active, int32_t output,
                         int32_t earliest, uint64_t cap) {
    if (!size || !geometry_ok(active, output, earliest)) return -1;
    if (earliest > output || !reserve(&cap, size[output])) return active + 1;
    int32_t cursor = active;
    while (cursor > earliest && reserve(&cap, size[cursor - 1])) --cursor;
    return cursor;
}

int32_t nexus_moe_suffix(const uint64_t *size, const uint64_t *expert, int32_t active, int32_t output,
                         int32_t earliest, uint64_t cap, int32_t *first_expert) {
    if (!size || !expert || !first_expert || !active || !geometry_ok(active, output, earliest)) return -1;
    *first_expert = active;
    if (earliest > output || !reserve(&cap, size[output])) return active + 1;

    int32_t dense = active;
    for (; dense > earliest; --dense) {
        const int32_t slot = dense - 1;
        if (!expert[slot] || expert[slot] >= size[slot]) return -1;
        if (!reserve(&cap, size[slot] - expert[slot])) break;
    }
    int32_t packed = active;
    while (packed > dense && reserve(&cap, expert[packed - 1])) --packed;
    *first_expert = packed;
    return dense;
}

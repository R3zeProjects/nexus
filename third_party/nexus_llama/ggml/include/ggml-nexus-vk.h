// Optional, versioned ggml Vulkan extension. Discover via ggml_backend_reg_get_proc_address.
// Inputs never cross a process boundary. Install once, before creating the logical device.
#pragma once
#include <ggml-backend.h>
#include <stdint.h>

enum { NXVK_AUTO = 0, NXVK_LOCAL = 1, NXVK_MAPPED_LOCAL = 2 };
enum { NXVK_DEFAULT = 0, NXVK_COMPUTE = 1, NXVK_TRANSFER = 2 };
struct nxvk_policy_v1 {
    uint64_t local_limit;       // aggregate VkDeviceMemory allocations on LOCAL heaps; 0 = observe
    uint64_t nonlocal_limit;    // separate aggregate on nonlocal heaps; not a process RAM limit
    uint32_t memory;            // auto, require device-local, require coherent host-visible local
    uint32_t queue;             // async copies: auto, compute or prefer transfer
    uint32_t submit_nodes;      // 0 = use backend default
};
struct nxvk_heap_v1 {
    uint64_t live, peak, allocations, frees, rejections;
    uint32_t memory_types, device_local;
};
struct nxvk_usage_v1 {
    nxvk_heap_v1 heaps[16];
    uint64_t live[2], peak[2]; // index = 0: nonlocal; 1: local
    uint64_t compute_submits, transfer_submits;
    uint32_t compute_family, transfer_family, async_transfer, submit_nodes, single_queue, memory_budget_ext;
};
// Independent optional extension: v1 policy/usage layouts are unchanged.
// Set output_rows once BEFORE device creation, then read back the tile count.
struct nxvk_head_v1 {
    uint32_t output_rows, max_storage_range;
    uint64_t tiled_matrices, tiles;
};
using nxvk_head_control_v1 = bool (*)(ggml_backend_dev_t, uint32_t, nxvk_head_v1 *);
using nxvk_configure_v1 = bool (*)(ggml_backend_dev_t, const nxvk_policy_v1 *);
using nxvk_read_v1 = bool (*)(ggml_backend_dev_t, nxvk_usage_v1 *);

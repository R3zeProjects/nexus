#pragma once
#include "ggml-nexus-vk.h"
#include <cassert>
#include <mutex>

namespace nxvk {
// Book the exact allocationSize, not the logical buffer size. No active
// policy means the stock backend never enters this object. Submission counts
// cover nonempty ggml_vk_submit batches only, not wait-only fence submissions.
// Both the weight offset and the corresponding F32 output offset must
// stay aligned. A multiple of 256 rows covers Vulkan alignments <= 256.
// Leave enough descriptor range for a whole tile even if it is dequantized.
inline uint32_t tile_rows(uint32_t range, uint64_t row_bytes, uint64_t columns) {
    if (!row_bytes || !columns || row_bytes > range || columns > range) return 0;
    uint64_t stride = row_bytes > columns ? row_bytes : columns;
    return uint32_t(range/(2*stride)) & ~uint32_t(255);
}

class Ledger {
    mutable std::mutex guard;
    nxvk_usage_v1 usage{};
    nxvk_head_v1 output{};
public:
    const nxvk_policy_v1 policy;
    explicit Ledger(nxvk_policy_v1 p) : policy(p) {}

    template<class Allocate>
    bool allocate(uint32_t heap, uint32_t type, bool local, uint64_t bytes, Allocate fn) {
        if (heap >= 16 || type >= 32 || !bytes) return false;
        const uint64_t limit = local ? policy.local_limit : policy.nonlocal_limit;
        std::lock_guard<std::mutex> lock(guard);
        auto & h = usage.heaps[heap];
        h.device_local = local;
        auto & n = usage.live[local];
        if (bytes > UINT64_MAX - n || (limit && (bytes > limit || n > limit - bytes))) {
            ++h.rejections;
            return false;
        }
        // Hold the device ledger across vkAllocateMemory. A Vulkan exception
        // leaves both charged totals unchanged, even if a fallback is tried.
        fn();
        n += bytes;
        if (n > usage.peak[local]) usage.peak[local] = n;
        h.live += bytes;
        if (h.live > h.peak) h.peak = h.live;
        h.memory_types |= uint32_t(1) << type;
        ++h.allocations;
        return true;
    }
    void release(uint32_t heap, uint64_t bytes) {
        std::lock_guard<std::mutex> lock(guard);
        auto & h = usage.heaps[heap];
        assert(bytes && bytes <= h.live && bytes <= usage.live[h.device_local]);
        h.live -= bytes;
        usage.live[h.device_local] -= bytes;
        ++h.frees;
    }
    void submit(bool transfer) {
        std::lock_guard<std::mutex> lock(guard);
        ++(transfer ? usage.transfer_submits : usage.compute_submits);
    }
    bool enable_head(uint32_t rows) {
        std::lock_guard<std::mutex> lock(guard);
        if (!rows || rows>32 || output.output_rows) return false;
        output.output_rows = rows;
        return true;
    }
    void tiled(uint32_t count) {
        std::lock_guard<std::mutex> lock(guard);
        ++output.tiled_matrices;
        output.tiles += count;
    }
    nxvk_head_v1 head() const {
        std::lock_guard<std::mutex> lock(guard);
        return output;
    }
    nxvk_usage_v1 read() const {
        std::lock_guard<std::mutex> lock(guard);
        return usage;
    }
};
} // namespace nxvk

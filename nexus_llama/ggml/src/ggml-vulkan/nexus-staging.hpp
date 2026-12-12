#pragma once
#include "ggml-nexus-vk.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace nxvk {
// Only a finite, explicit Nexus budget opts into smaller transfers. A
// VkMemoryRequirements-based ledger still guards every actual allocation.
// The staging type can reside on either heap: use the smaller nonzero
// budget to choose a working window, not as a substitute for accounting.
inline size_t staging_window(const nxvk_policy_v1 & p) {
    const uint64_t cap=p.local_limit && p.nonlocal_limit
        ? std::min(p.local_limit,p.nonlocal_limit)
        : std::max(p.local_limit,p.nonlocal_limit);
    if (!cap) return 0;
    return size_t(std::min<uint64_t>(8u<<20,std::max<uint64_t>(4096,(cap/8)&~uint64_t(4095))));
}

// The caller is the blocking fallback, never an in-flight asynchronous
// transfer. False means the original (unsplit) transfer must be used. The
// callback finishes each slice before the same staging bytes can be reused.
// It receives tensor/host offsets, width, row count and both new strides.
template<class Copy>
bool split_staging(size_t cap, size_t width, size_t rows, size_t tensor, size_t host, Copy copy) {
    if (!cap || !rows || !width || width<=cap/rows) return false;
    const auto valid=[&](size_t pitch) { return !pitch || rows-1<=(SIZE_MAX-width)/pitch; };
    if (!valid(tensor) || !valid(host)) throw std::overflow_error("Nexus staging extent overflow");
    if (tensor==width && host==width) {
        width*=rows;
        rows=1;
    }
    if (width>cap) {
        for (size_t r=0;r<rows;r++) {
            for (size_t x=0;x<width;) {
                const size_t n=std::min(width-x,cap);
                copy(r*tensor+x,r*host+x,n,1,n,n);
                x+=n;
            }
        }
    } else {
        const size_t block=cap/width;
        for (size_t r=0;r<rows;) {
            const size_t n=std::min(rows-r,block);
            copy(r*tensor,r*host,width,n,tensor,host);
            r+=n;
        }
    }
    return true;
}
} // namespace nxvk

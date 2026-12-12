#pragma once

// Process-local, bit-preserving checkpoint archive. No on-disk parsing or ABI.
#include "policy.hpp"
#include <cstring>
#include <limits>
#define XXH_INLINE_ALL
#include "../../vendor/hash/xxhash/xxhash.h"
#undef XXH_INLINE_ALL

namespace nx {
using Image = std::vector<uint8_t>;

// A columnar prefix lens for this fork's llama_state_seq_get_data() stream.
// Read the first ordinary K/V section only. Preserve recurrence and indexer
// bytes separately for each cut, even if they look similar.
class PrefixDelta {
    struct Cut {
        uint32_t count;
        size_t bytes;
        uint64_t hash;
        Image tail;
    };
    Image head;
    Tokens ids;
    std::vector<Cut> cuts;
    size_t budget, max_cuts, extra = 0;
    uint64_t logical = 0;
    size_t head_end = 0;

    static uint32_t u32(const uint8_t * p) {
        uint32_t n;
        std::memcpy(&n, p, sizeof(n));
        return n;
    }
    static uint64_t u64(const uint8_t * p) {
        uint64_t n;
        std::memcpy(&n, p, sizeof(n));
        return n;
    }

    // Only the single-sequence, contiguous, position-zero layout is eligible.
    // Mode: compare to an existing image, write a new one, or validate only.
    // No bytes are inferred from tensor values or from a hash match.
    static bool project(const Image & src, size_t n, uint32_t count,
                        const uint8_t * expected, uint8_t * out, size_t dst_size,
                        size_t & src_end, size_t & dst_end) {
        if (!count || count > n || src.size() < 32 || dst_size < 32 ||
            u32(src.data()) != 0xaf143cd8u || u32(src.data()+4) != 0 ||
            u32(src.data()+8) != 1 || u32(src.data()+12) != n) return false;
        size_t s = 0, d = 0;
        auto transfer = [&](size_t take, size_t whole, const void * replacement = nullptr) {
            if (take > whole || whole > src.size()-s || take > dst_size-d) return false;
            const void * p = replacement ? replacement : src.data()+s;
            if (expected && std::memcmp(expected+d, p, take)) return false;
            if (out) std::memcpy(out+d, p, take);
            s += whole;
            d += take;
            return true;
        };
        if (!transfer(12, 12) || !transfer(4, 4, &count)) return false;
        // Cell: pos, number of sequences, optional (x,y,token), seq_id.
        auto cells_match = [&](size_t width) {
            if (n > (src.size()-s)/width) return false;
            for (size_t i=0; i<n; ++i) {
                const auto p = src.data()+s+i*width;
                if (u32(p)!=i || u32(p+4)!=1 || u32(p+width-4)!=0) return false;
            }
            return true;
        };
        // n >= 2 when projecting a previous cut. One-token roots are opaque.
        if (n < 2) return false;
        const size_t cell = cells_match(12) ? 12 : cells_match(24) ? 24 : 0;
        if (!cell || !transfer(count*cell, n*cell) || src.size()-s < 16) return false;
        const uint32_t transposed = u32(src.data()+s), layers = u32(src.data()+s+4);
        if (transposed > 1 || !layers || layers > 4096 || !transfer(16, 16)) return false;
        for (size_t pass=0; pass<2; ++pass) {
            for (size_t layer=0; layer<layers; ++layer) {
                if (src.size()-s < 12) return false;
                const auto p = src.data()+s;
                const bool column = pass && transposed;
                const uint64_t step = column ? u32(p+4) : u64(p+4);
                const size_t rows = column ? u32(p+8) : 1;
                if (!step || !rows || !transfer(12, 12)) return false;
                // Validate all products before advancing either buffer.
                if (step > (src.size()-s)/n || rows > (src.size()-s)/(size_t(step)*n)) return false;
                for (size_t row=0; row<rows; ++row) {
                    if (!transfer(count*size_t(step), n*size_t(step))) return false;
                }
            }
        }
        src_end = s;
        dst_end = d;
        return true;
    }

    void evict() {
        const size_t i = cuts.size()>1 ? 1 : 0; // keep the common root
        extra -= cuts[i].tail.capacity();
        logical -= cuts[i].bytes;
        cuts.erase(cuts.begin()+i);
    }
    static uint64_t checksum(const Image & b) { return XXH3_64bits(b.data(), b.size()); }
    size_t fixed() const { return sizeof(*this)+cuts.capacity()*sizeof(Cut); }

public:
    PrefixDelta(size_t bytes, size_t slots) : budget(bytes), max_cuts(slots) {}
    void clear() {
        Image{}.swap(head);
        Tokens{}.swap(ids);
        std::vector<Cut>{}.swap(cuts);
        extra = head_end = 0;
        logical = 0;
    }
    size_t size() const { return cuts.size(); }
    size_t bytes() const {
        return cuts.empty() ? 0 : fixed()+head.capacity()+ids.capacity()*sizeof(int32_t)+extra;
    }
    uint64_t full_bytes() const { return logical; }
    size_t latest_bytes() const { return head.size(); }
    size_t tail_bytes() const { return extra; }
    size_t largest_restore() const {
        size_t result=0;
        for (size_t i=1;i<cuts.size();++i) result=std::max(result,cuts[i-1].bytes);
        return result;
    }
    // How much the last new checkpoint grew the logical retained payload,
    // with an existing preceding archive. Not a transport encoding or a
    // reduction in process RSS. Physical reserved capacity is in bytes().
    size_t marginal_bytes() const {
        if (cuts.size()<2) return 0;
        const auto & prev = cuts[cuts.size()-2];
        if (prev.tail.size()>prev.bytes || prev.bytes-prev.tail.size()>head.size()) return 0;
        return sizeof(Cut)+(ids.size()-prev.count)*sizeof(int32_t)+head.size()-(prev.bytes-prev.tail.size());
    }
    size_t metadata_bytes() const { return max_cuts*sizeof(Cut)+sizeof(*this); }
    bool fits(size_t n, size_t b) const {
        if (!b || !n || !max_cuts || max_cuts > 8192 || n > 1048576 ||
            b > budget || metadata_bytes() > budget-b) return false;
        return n <= (budget-b-metadata_bytes())/sizeof(int32_t);
    }
    bool already_recorded(const Tokens & x) const {
        return x.size() <= ids.size() && std::equal(x.begin(), x.end(), ids.begin());
    }
    // "room" is the currently available scratch allowance AFTER the caller
    // has captured the new state. Reject rather than borrowing beyond a cap.
    bool append(const Tokens & x, Image && incoming, size_t room) {
        if (!fits(x.size(), incoming.capacity()) || already_recorded(x)) return false;
        size_t src_end=0, old_end=0;
        bool link = !cuts.empty() && max_cuts>1 && x.size()>ids.size() &&
                    std::equal(ids.begin(),ids.end(),x.begin()) &&
                    project(incoming,x.size(),uint32_t(ids.size()),head.data(),nullptr,head.size(),src_end,old_end);
        const size_t index_bytes = cuts.capacity() ? 0 : max_cuts*sizeof(Cut);
        const size_t id_bytes = x.size()*sizeof(int32_t);
        if (index_bytes > room || id_bytes > room-index_bytes) return false;
        Tokens fresh(x);
        if (!cuts.capacity()) cuts.reserve(max_cuts);
        if (fixed() > budget-incoming.capacity() ||
            fresh.capacity() > (budget-incoming.capacity()-fixed())/sizeof(int32_t)) return false;
        const size_t spare = budget-fixed()-incoming.capacity()-fresh.capacity()*sizeof(int32_t);
        const size_t suffix = link ? head.size()-old_end : 0;
        Image tail;
        if (link && suffix) {
            if (suffix > room-index_bytes-id_bytes || suffix > spare) link = false;
            else tail = Image(head.begin()+old_end,head.end());
        }
        if (!link || tail.capacity() > spare) {
            cuts.clear();
            logical = extra = 0;
            src_end = 0;
        } else {
            // Evict old leaves, not the root, while the newest base is live.
            cuts.back().tail = std::move(tail);
            extra += cuts.back().tail.capacity();
            while (!cuts.empty() && (cuts.size() >= max_cuts || extra > spare)) evict();
        }
        const auto hash = checksum(incoming);
        head.swap(incoming); // lend the previous allocation back to this request
        ids = std::move(fresh);
        head_end = src_end;
        cuts.push_back({uint32_t(ids.size()),head.size(),hash,{}});
        logical += head.size();
        return true;
    }
    size_t find(const Tokens & prompt) const {
        size_t shared = 0;
        while (shared<ids.size() && shared+1<prompt.size() && prompt[shared]==ids[shared]) ++shared;
        size_t i=cuts.size();
        while (i && cuts[i-1].count>shared) --i;
        return i;  // 1-based; zero is a miss
    }
    uint32_t count(size_t i) const {
        return i && i<=size() ? cuts[i-1].count : 0;
    }
    // Latest checkpoint: zero-copy. Older: one bounded reconstruction, no
    // chain traversal. No data are passed to llama before the full checksum.
    const Image * read(size_t i, Image & scratch, size_t room) const {
        if (!i || i>size()) return nullptr;
        const auto & cut = cuts[i-1];
        if (i==size()) return checksum(head)==cut.hash ? &head : nullptr;
        if (!cut.bytes || cut.bytes > room || cut.bytes > budget || !head_end) return nullptr;
        if (scratch.capacity()<cut.bytes) {
            Image{}.swap(scratch);
            scratch.reserve(cut.bytes);
        }
        scratch.resize(cut.bytes);
        size_t src_end=0, dst_end=0;
        if (!project(head,ids.size(),cut.count,nullptr,scratch.data(),scratch.size(),src_end,dst_end) ||
            src_end!=head_end || cut.tail.size()!=scratch.size()-dst_end) return nullptr;
        if (!cut.tail.empty()) std::memcpy(scratch.data()+dst_end,cut.tail.data(),cut.tail.size());
        return checksum(scratch)==cut.hash ? &scratch : nullptr;
    }
};

} // namespace nx

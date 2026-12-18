#pragma once

// CPU weight-only expert windows. The original, read-only mapping stays
// valid for dense weights and metadata. No route changes and no staging
// buffer: one view per selected expert, borrowed through the node barrier.
#include "llama-ext.h"
#include <ggml-nexus-profile.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#ifdef _WIN32
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace nx {
class ExpertWindow {
    static constexpr size_t max_experts = 4096;
    static constexpr size_t max_views = 32768;
    const llama_nexus_view_source src;
    size_t capacity, page=0, granularity=0;
    uint64_t calls=0, selected=0, hits=0, evictions=0, opened=0, failures=0;
    size_t live=0, peak=0, required_peak=0;
    uint64_t rejected_before_mapping=0;
    // One source per window. Never keep a list iterator across an eviction.
    const bool retain;
    size_t anchor_key=0, anchor_length=0, anchor_charge=0;
    uint64_t anchor_hits=0, anchor_fallbacks=0;
    uint64_t requested_bytes=0, hit_bytes=0, opened_bytes=0, evicted_bytes=0;
    uint64_t opened_charged=0, hit_charged=0, evicted_charged=0, open_ns=0;
    struct Timer {
        uint64_t & total;
        std::chrono::steady_clock::time_point begin=std::chrono::steady_clock::now();
        ~Timer() {
            total+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-begin).count());
        }
    };
    const char * error=nullptr;
    std::array<const uint8_t *, max_experts> rows{};
    // A small bounded admission sketch resists a full layer sweep greater
    // than the view budget. Hash collisions affect only eviction order;
    // data lookup always checks the exact file offset and length.
    std::array<uint8_t,65536> frequency{};
    uint64_t rescued=0;
    uint8_t & score(size_t key) {
        return frequency[(uint64_t(key>>5)*UINT64_C(11400714819323198485))>>48];
    }
    struct View {
        size_t key, bytes, mapped;
        const uint8_t * base=nullptr;
        uint64_t pinned;
        View(size_t key, size_t bytes, size_t mapped, uint64_t pinned):
            key(key),bytes(bytes),mapped(mapped),pinned(pinned) {}
        View(const View &)=delete;
        View & operator=(const View &)=delete;
        bool release() noexcept {
            if (!base) return true;
#ifdef _WIN32
            if (!UnmapViewOfFile(base)) return false;
#elif defined(__unix__) || defined(__APPLE__)
            if (munmap(const_cast<uint8_t *>(base),mapped)) return false;
#endif
            base=nullptr;
            return true;
        }
        ~View() { release(); }
    };
    std::list<View> ages;
    std::unordered_map<size_t,std::list<View>::iterator> index;
    const uint8_t * map(size_t start, size_t length) const noexcept {
#ifdef _WIN32
        const auto offset=uint64_t(start);
        return static_cast<const uint8_t *>(MapViewOfFile(reinterpret_cast<HANDLE>(src.handle),
            FILE_MAP_READ,DWORD(offset>>32),DWORD(offset),length));
#elif defined(__unix__) || defined(__APPLE__)
        if (off_t(start)<0 || size_t(off_t(start))!=start) return nullptr;
        auto * addr=mmap(nullptr,length,PROT_READ,MAP_SHARED,static_cast<int>(src.handle),off_t(start));
        return addr==MAP_FAILED?nullptr:static_cast<const uint8_t *>(addr);
#else
        (void)start; (void)length;
        return nullptr;
#endif
    }
    size_t charge(size_t key, size_t length) const {
        // key + length was validated against src.bytes, so lead + length fits.
        const size_t bytes=key%granularity+length;
        if (bytes>SIZE_MAX-(page-1)) return 0;
        return (bytes+page-1)/page*page;
    }
    void protect(size_t key, size_t required, size_t unique) {
        if (!anchor_charge || key==anchor_key) return; // same key: normal hit or alias error
        const auto found=index.find(anchor_key);
        if (found==index.end() || found->second->bytes!=anchor_length ||
            required>capacity-anchor_charge || unique>=max_views) {
            // Protection cannot force an otherwise admissible request to fail.
            anchor_length=anchor_charge=0;
            ++anchor_fallbacks;
            return;
        }
        // open() assumes a contiguous pinned prefix. This is not a cache hit.
        found->second->pinned=calls;
        ages.splice(ages.begin(),ages,found->second);
    }
    const uint8_t * open(size_t key, size_t length) {
        Timer elapsed{open_ns};
        const size_t lead=key%granularity;
        const size_t bytes=lead+length;
        const size_t charged=charge(key,length);
        if (!charged) { error="expert_window_range"; return nullptr; }
        if (charged>capacity) { error="expert_window_too_small"; return nullptr; }
        while (live>capacity-charged || ages.size()>=max_views) {
            if (ages.empty() || ages.back().pinned==calls) {
                error="expert_window_too_small";
                return nullptr;
            }
            auto victim=std::prev(ages.end());
            if (retain) {
                // Scan-resistant MRU eviction for cyclic transformer layer sweeps:
                // evict the most recently used unpinned view (just finished, needed
                // farthest in the future) rather than LRU (needed next on the next
                // token), eliminating 0%-hit cyclic scan thrashing at any window size.
                auto it=ages.begin();
                while (it!=ages.end() && it->pinned==calls) ++it;
                if (it!=ages.end()) {
                    victim=it;
                    if (victim!=std::prev(ages.end())) ++rescued;
                }
            } else {
                auto cursor=victim;
                for (int i=1;i<32 && cursor!=ages.begin() && score(victim->key)>1;++i) {
                    --cursor;
                    if (cursor->pinned==calls) break;
                    if (score(cursor->key)<score(victim->key)) victim=cursor;
                }
                if (victim!=std::prev(ages.end())) ++rescued;
            }
            if (!victim->release()) { error="expert_window_unmap"; return nullptr; }
            if (anchor_charge && victim->key==anchor_key) anchor_length=anchor_charge=0;
            evicted_bytes+=victim->bytes;
            evicted_charged+=victim->mapped;
            live-=victim->mapped;
            index.erase(victim->key);
            ages.erase(victim);
            ++evictions;
        }
        ages.emplace_front(key,length,charged,calls);
        auto & v=ages.front();
        v.base=map(key-lead,bytes);
        if (!v.base) {
            ages.pop_front();
            error="expert_window_map";
            return nullptr;
        }
        try {
            index.emplace(key,ages.begin());
        } catch (...) {
            ages.pop_front();
            throw;
        }
        ++opened;
        opened_bytes+=length;
        opened_charged+=charged;
        live+=charged;
        peak=std::max(peak,live);
        return v.base+lead;
    }
    bool resolve(const ggml_tensor * w, const ggml_tensor * ids, bool dense=false) {
        ++calls;
        error=nullptr;
        const auto from=reinterpret_cast<uintptr_t>(w->data);
        const auto origin=reinterpret_cast<uintptr_t>(src.origin);
        if (from<origin || from-origin>=src.bytes || w->ne[2]<1 || w->ne[2]>int64_t(max_experts) ||
            w->ne[1]<1 || !w->nb[1] || !w->nb[2] ||
            uint64_t(w->ne[1])>w->nb[2]/w->nb[1] || w->nb[1]!=ggml_row_size(w->type,w->ne[0]) ||
            !ids->data || ids->type!=GGML_TYPE_I32) {
            error="expert_window_layout"; return false;
        }
        const size_t offset=from-origin;
        const size_t length=w->nb[1]*size_t(w->ne[1]);
        if (length>src.bytes-offset || size_t(w->ne[2]-1)>(src.bytes-offset-length)/w->nb[2]) {
            error="expert_window_range"; return false;
        }
        std::array<bool,max_experts> needed{};
        std::array<uint16_t,max_experts> missing;
        size_t unique=0, required=0;
        // Plan the entire product before modifying scores, LRU or mappings.
        // Count each unique ID once including platform-specific alignment.
        std::fill_n(rows.begin(),size_t(w->ne[2]),nullptr);
        for (int64_t i=0;i<ids->ne[1];++i) for (int64_t j=0;j<ids->ne[0];++j) {
            int32_t id;
            std::memcpy(&id,static_cast<const uint8_t *>(ids->data)+i*ids->nb[1]+j*ids->nb[0],sizeof(id));
            if (id==-1) continue;
            if (id<0 || id>=w->ne[2]) { error="expert_window_router"; return false; }
            if (needed[id]) continue;
            needed[id]=true;
            const size_t amount=charge(offset+size_t(id)*w->nb[2],length);
            if (!amount || required>SIZE_MAX-amount) {
                error="expert_window_range"; return false;
            }
            required+=amount;
            missing[unique++]=uint16_t(id);
        }
        required_peak=std::max(required_peak,required);
        if (required>capacity || unique>max_views) {
            ++rejected_before_mapping;
            error="expert_window_too_small"; return false;
        }
        // Anchor only the explicitly dense callback. No routed tensor ever
        // participates, even if the request contains a single expert.
        if (dense && retain && unique==1) protect(offset,required,unique);
        // Pin hits before opening any misses. Compact in place: nmissing<=i.
        size_t nmissing=0;
        for (size_t i=0;i<unique;++i) {
            const size_t id=missing[i];
            ++selected;
            requested_bytes+=length;
            const size_t key=offset+size_t(id)*w->nb[2];
            if (selected%32768==0) for (auto & count:frequency) count>>=1;
            auto & count=score(key);
            if (count<255) ++count;
            const auto found=index.find(key);
            if (found==index.end()) { missing[nmissing++]=uint16_t(id); continue; }
            auto v=found->second;
            if (v->bytes!=length) { error="expert_window_alias"; return false; }
            v->pinned=calls;
            ages.splice(ages.begin(),ages,v);
            rows[id]=v->base+key%granularity;
            ++hits;
            hit_bytes+=length;
            hit_charged+=v->mapped;
            if (dense && anchor_charge && key==anchor_key) ++anchor_hits;
        }
        for (size_t i=0;i<nmissing;++i) {
            const size_t id=missing[i];
            rows[id]=open(offset+id*w->nb[2],length);
            if (!rows[id]) return false;
        }
        if (dense && retain && unique==1 && required>capacity/2) {
            anchor_key=offset;
            anchor_length=length;
            anchor_charge=required;
        }
        return true;
    }
public:
    ExpertWindow(llama_nexus_view_source source, size_t cap, bool anchor=false):
        src(source),capacity(cap),retain(anchor) {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        page=info.dwPageSize;
        granularity=info.dwAllocationGranularity;
#elif defined(__unix__) || defined(__APPLE__)
        const long p=sysconf(_SC_PAGESIZE);
        if (p>0) page=granularity=size_t(p);
#endif
        if (!src.origin || src.handle==-1 || !src.bytes || !page || !granularity || granularity%page || !capacity)
            throw std::runtime_error("expert_window_unavailable");
    }
    ExpertWindow(const ExpertWindow &)=delete;
    ExpertWindow & operator=(const ExpertWindow &)=delete;
    static const uint8_t * const * lookup(void * arg, const ggml_tensor * w, const ggml_tensor * ids) noexcept {
        auto & self=*static_cast<ExpertWindow *>(arg);
        try {
            if (self.resolve(w,ids)) return self.rows.data();
        } catch (...) { self.error="expert_window_allocation"; }
        ++self.failures;
        return nullptr; // abort the graph, never silently read unbounded original weights
    }
    // Dense weight products have exactly one two-dimensional slice.
    // Reuse the same platform-specific range validation, pinning and LRU
    // without mutating any tensor, including the tied embedding table.
    static const uint8_t * dense_lookup(void * arg, const ggml_tensor * w) noexcept {
        auto & self=*static_cast<ExpertWindow *>(arg);
        if (!w || w->ne[2]!=1 || w->ne[3]!=1) {
            ++self.failures; self.error="dense_window_layout"; return nullptr;
        }
        ggml_tensor one{};
        int32_t zero=0;
        one.type=GGML_TYPE_I32;
        one.ne[0]=one.ne[1]=1;
        one.nb[0]=one.nb[1]=sizeof(zero);
        one.data=&zero;
        try {
            if (self.resolve(w,&one,true)) return self.rows[0];
        } catch (...) { self.error="expert_window_allocation"; }
        ++self.failures;
        return nullptr;
    }
    const char * last_error() const { return error; }
    std::string dense_error() const {
        std::string s=error?error:"dense_window_unknown";
        if (s.compare(0,7,"expert_")==0) s.replace(0,7,"dense_");
        if (required_peak>capacity)
            s+=":min_bytes="+std::to_string(required_peak);
        return s;
    }
    void clear_error() { error=nullptr; }
    nlohmann::json status() const {
        return {{"scope","selected CPU weight-only expert file views; not RSS, physical cache or disk IO"},
            {"product_peak_required_bytes",required_peak},{"admission_rejections",rejected_before_mapping},
            {"policy",retain?"anchor":"legacy"},{"anchor_hits",anchor_hits},
            {"anchor_bytes",anchor_length},{"anchor_charged_bytes",anchor_charge},
            {"anchor_fallbacks",anchor_fallbacks},{"requested_bytes",requested_bytes},
            {"hit_bytes",hit_bytes},{"opened_bytes",opened_bytes},{"evicted_bytes",evicted_bytes},
            {"opened_charged_bytes",opened_charged},{"hit_charged_bytes",hit_charged},
            {"evicted_charged_bytes",evicted_charged},{"map_evict_ns",open_ns},
            {"limit_bytes",capacity},{"live_bytes",live},{"peak_bytes",peak},{"page_bytes",page},
            {"alignment_bytes",granularity},{"calls",calls},{"selected",selected},{"hits",hits},
            {"sketch_bytes",frequency.size()},{"non_lru_evictions",rescued},
            {"opened",opened},{"evicted",evictions},{"failures",failures},{"live_views",ages.size()}};
    }
};
} // namespace nx

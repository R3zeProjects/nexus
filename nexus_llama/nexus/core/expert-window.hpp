#pragma once

// CPU weight-only expert windows. The original, read-only mapping stays
// valid for dense weights and metadata. No route changes and no staging
// buffer: one view per selected expert, borrowed through the node barrier.
#include "llama-ext.h"
#include <ggml-nexus-profile.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <list>
#include <stdexcept>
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
    size_t live=0, peak=0;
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
    const uint8_t * open(size_t key, size_t length) {
        const size_t lead=key%granularity;
        const size_t bytes=lead+length; // range already checked against source
        if (bytes>SIZE_MAX-(page-1)) { error="expert_window_range"; return nullptr; }
        const size_t charged=(bytes+page-1)/page*page;
        if (charged>capacity) { error="expert_window_too_small"; return nullptr; }
        while (live>capacity-charged || ages.size()>=max_views) {
            if (ages.empty() || ages.back().pinned==calls) {
                error="expert_window_too_small";
                return nullptr;
            }
            auto victim=std::prev(ages.end());
            auto cursor=victim;
            for (int i=1;i<32 && cursor!=ages.begin() && score(victim->key)>1;++i) {
                --cursor;
                if (cursor->pinned==calls) break;
                if (score(cursor->key)<score(victim->key)) victim=cursor;
            }
            if (victim!=std::prev(ages.end())) ++rescued;
            if (!victim->release()) { error="expert_window_unmap"; return nullptr; }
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
        live+=charged;
        peak=std::max(peak,live);
        return v.base+lead;
    }
    bool resolve(const ggml_tensor * w, const ggml_tensor * ids) {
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
        size_t nmissing=0;
        // Pin all hits before any eviction. Duplicate IDs within a product
        // share a single view even if they run in independent DAG jobs.
        for (int64_t i=0;i<ids->ne[1];++i) for (int64_t j=0;j<ids->ne[0];++j) {
            int32_t id;
            std::memcpy(&id,static_cast<const uint8_t *>(ids->data)+i*ids->nb[1]+j*ids->nb[0],sizeof(id));
            if (id==-1) continue;
            if (id<0 || id>=w->ne[2]) { error="expert_window_router"; return false; }
            if (needed[id]) continue;
            needed[id]=true;
            ++selected;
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
        }
        for (size_t i=0;i<nmissing;++i) {
            const size_t id=missing[i];
            rows[id]=open(offset+id*w->nb[2],length);
            if (!rows[id]) return false;
        }
        return true;
    }
public:
    ExpertWindow(llama_nexus_view_source source, size_t cap): src(source),capacity(cap) {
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
    const char * last_error() const { return error; }
    void clear_error() { error=nullptr; }
    nlohmann::json status() const {
        return {{"scope","selected CPU weight-only expert file views; not RSS, physical cache or disk IO"},
            {"limit_bytes",capacity},{"live_bytes",live},{"peak_bytes",peak},{"page_bytes",page},
            {"alignment_bytes",granularity},{"calls",calls},{"selected",selected},{"hits",hits},
            {"sketch_bytes",frequency.size()},{"non_lru_evictions",rescued},
            {"opened",opened},{"evicted",evictions},{"failures",failures},{"live_views",ages.size()}};
    }
};
} // namespace nx

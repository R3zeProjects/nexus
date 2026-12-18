// Включается один раз: вместо блока Nexus в производном ggml-backend.cpp.
// Предыдущее частное объявление CPU-интерфейса не становится внешним ABI.
#pragma once
#include "nexus_next/pages.hpp"
#if defined(NEXT_BITS)
#include "nexus_next/checked_bits.hpp"
#else
#include "nexus_next/checked_bounds.hpp"
#endif
#include <limits>
#include <vector>

namespace nexus::next::native::pages {
namespace api=::nexus::next::v1;
using Counters=ggml_nexus_kv_pages_v1;
using Slot=api::PageSlot<Counters,struct LocalKvTag>;
using Memory=api::SystemPages;
#ifdef NEXT_BITS
using Add=api::CheckedBits;
#else
using Add=api::CheckedBounds;
#endif
[[nodiscard]] inline api::PageBlock block(ggml_backend_buffer_t b,api::PageKind kind) noexcept {
    return {b->context,b->size,ggml_backend_buft_get_alignment(b->buft),kind};
}
template<api::PageKind Kind>
void release(ggml_backend_buffer_t buffer) noexcept { Memory::release(block(buffer,Kind)); }
template<api::PageKind Kind>
void clear(ggml_backend_buffer_t buffer,std::uint8_t value) noexcept {
    api::clear_pages<Memory>(block(buffer,Kind),value);
}

struct CpuSink final {
    static constexpr int version=1;
    using Handle=ggml_backend_buffer;
    [[nodiscard]] Handle* adopt(api::PageBlock b) {
        auto handlers=ggml_backend_cpu_buffer_i;
        if (b.kind==api::PageKind::mapped) {
            handlers.free_buffer=release<api::PageKind::mapped>;
            handlers.clear=clear<api::PageKind::mapped>;
        } else {
            handlers.free_buffer=release<api::PageKind::ordinary>;
            handlers.clear=clear<api::PageKind::ordinary>;
        }
        // Буфер не зависит ни от временной фабрики, ни от счётчиков.
        return ggml_backend_buffer_init(ggml_backend_cpu_buffer_type(),handlers,b.data,b.size);
    }
};
static_assert(api::PageSinkV1<CpuSink>);

[[nodiscard]] inline ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t,std::size_t n) noexcept {
    auto* raw=Slot::get();
    if (!raw) return nullptr;
    const auto alignment=ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
    api::PageRequest request{api::Bytes{static_cast<api::Count>(n)},alignment,
                             {true,raw->require_demand!=0,api::Bytes{raw->minimum_bytes}}};
    api::PageStats stats{api::Bytes{raw->mapped_bytes},api::Bytes{raw->fallback_bytes},
                         raw->mapped_buffers,raw->no_hugepage_buffers};
    CpuSink sink;
    auto handle=api::publish_pages<Add,Memory>(request,stats,sink);
    if (!handle) return nullptr;
    raw->mapped_bytes=stats.mapped.count();
    raw->fallback_bytes=stats.fallback.count();
    raw->mapped_buffers=stats.buffers;
    raw->no_hugepage_buffers=stats.small_pages;
    return *handle;
}

[[nodiscard]] inline ggml_backend_buffer_t bind_tensors(ggml_context* ctx,Counters& active) {
    auto* cpu=ggml_backend_cpu_buffer_type();
    const auto alignment=ggml_backend_buft_get_alignment(cpu);
    std::vector<ggml_tensor*> tensors;
    api::Bytes total{};
    for (auto* t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t)) {
        if (tensors.size()>=static_cast<std::size_t>(std::numeric_limits<int>::max())) return nullptr;
        tensors.push_back(t);
        if (t->data || t->view_src) continue;
        const auto size=ggml_backend_buft_get_alloc_size(cpu,t);
        auto sum=api::padded_extent<Add>(total,api::Bytes{static_cast<api::Count>(size)},alignment);
        if (!sum) return nullptr;
        total=*sum;
    }
    if (!total.count() || total.count()>ggml_backend_buft_get_max_size(cpu)) return nullptr;
    auto factory=*cpu;
    factory.iface.alloc_buffer=allocate;
    factory.iface.alloc_buffer_n=nullptr;
    auto staged=active;
    api::PageScope<Slot> nested{&staged};
    auto* result=ggml_backend_buft_alloc_buffer_n(&factory,tensors.data(),static_cast<int>(tensors.size()));
    if (result) active=staged;
    return result;
}
} // namespace nexus::next::native::pages

ggml_nexus_kv_pages_v1* ggml_nexus_kv_scope(ggml_nexus_kv_pages_v1* state) {
    return ::nexus::next::native::pages::Slot::exchange(state);
}
bool ggml_nexus_kv_active(void) {
    return ::nexus::next::native::pages::Slot::get()!=nullptr;
}
ggml_backend_buffer_t ggml_nexus_alloc_zeroed_cpu_kv(ggml_context* ctx) {
    auto* stats=::nexus::next::native::pages::Slot::get();
    if (!ctx || !stats || !ggml_get_no_alloc(ctx)) return nullptr;
    try {
        return ::nexus::next::native::pages::bind_tensors(ctx,*stats);
    } catch (...) {
        // Отказ при подготовке указателей/плана. Не выбрасывать исключение через C.
        return nullptr;
    }
}

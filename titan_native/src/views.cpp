#include "nexus_next/views.hpp"
#include <bitset>
#include <cstring>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace nexus::next::v1 {
namespace {
using E=ViewError;
constexpr auto maximum=std::numeric_limits<Count>::max();
constexpr auto addressable=static_cast<Count>(std::numeric_limits<std::ptrdiff_t>::max());
static_assert(sizeof(std::size_t)<=sizeof(Count));
}
const char* view_reason(ViewError e) noexcept {
    switch (e) {
    case E::none: return nullptr;
    case E::unavailable: return "expert_window_unavailable";
    case E::layout: return "expert_window_layout";
    case E::dense_layout: return "dense_window_layout";
    case E::range: return "expert_window_range";
    case E::router: return "expert_window_router";
    case E::alias: return "expert_window_alias";
    case E::too_small: return "expert_window_too_small";
    case E::map: return "expert_window_map";
    case E::unmap: return "expert_window_unmap";
    case E::allocation: return "expert_window_allocation";
    }
    return "expert_window_unknown";
}
bool valid_window(ViewConfig q) noexcept {
    return q.file.count() && q.capacity.count() && q.page.count() && q.granularity.count() &&
           q.granularity.count()%q.page.count()==0;
}
ViewResult<Segment> aligned_view(ViewConfig q,Count key,Count length) noexcept {
    if (!valid_window(q)) return std::unexpected(E::unavailable);
    if (!length || key>=q.file.count() || length>q.file.count()-key) return std::unexpected(E::range);
    const auto lead=key%q.granularity.count(), bytes=lead+length;
    const auto remainder=bytes%q.page.count(), padding=remainder?q.page.count()-remainder:0;
    if (bytes>addressable || bytes>maximum-padding) return std::unexpected(E::range);
    return Segment{key-lead,bytes,bytes+padding,lead};
}
ViewResult<std::size_t> id_extent(IdShape shape) noexcept {
    const auto [cols,rows,along,down]=shape;
    if (!cols || !rows || (cols>1 && !along.count()) || (rows>1 && !down.count()))
        return std::unexpected(E::layout);
    constexpr Count width=sizeof(std::int32_t);
    if (cols>1 && along.count()>(addressable-width)/(cols-1)) return std::unexpected(E::range);
    const auto row=width+(cols-1)*along.count();
    if (rows>1 && down.count()>(addressable-row)/(rows-1)) return std::unexpected(E::range);
    const auto total=row+(rows-1)*down.count();
    if (cols>total/width/rows) return std::unexpected(E::layout);
    return static_cast<std::size_t>(total);
}

ViewResult<ViewPlan> plan_views(ViewConfig q,ViewMatrix w,IdGrid grid,bool dense) noexcept {
    if (!valid_window(q)) return std::unexpected(E::unavailable);
    if (dense && w.slices!=1) return std::unexpected(E::dense_layout);
    const auto file=q.file.count(), row=w.row.count(), base=w.offset.count(), step=w.stride.count();
    if (base>=file || !row || !w.rows || w.rows>step/row || !w.slices || w.slices>max_experts)
        return std::unexpected(E::layout);
    ViewPlan plan;
    plan.length=row*w.rows;
    if (plan.length>file-base || w.slices-1>(file-base-plan.length)/step)
        return std::unexpected(E::range);
    if (dense) {
        auto area=aligned_view(q,base,plan.length);
        if (!area) return std::unexpected(area.error());
        plan.used=1;
        plan.required=area->charge;
        return plan;
    }
    const auto need=id_extent(grid.shape);
    if (!need) return std::unexpected(need.error());
    if (grid.data.size()<*need) return std::unexpected(E::range);
    std::bitset<max_experts> seen;
    const auto [cols,rows,along,down]=grid.shape;
    for (Count i=0;i<rows;++i) for (Count j=0;j<cols;++j) {
        std::int32_t id{};
        const auto location=i*down.count()+j*along.count();
        std::memcpy(&id,grid.data.data()+static_cast<std::size_t>(location),sizeof(id));
        if (id==-1) continue;
        if (id<0 || static_cast<Count>(id)>=w.slices) return std::unexpected(E::router);
        const auto pos=static_cast<std::size_t>(id);
        if (seen[pos]) continue;
        seen[pos]=true;
        auto area=aligned_view(q,base+pos*step,plan.length);
        if (!area || area->charge>maximum-plan.required) return std::unexpected(E::range);
        plan.required+=area->charge;
        plan.ids[plan.used++]=static_cast<std::uint16_t>(pos);
    }
    return plan;
}
ViewConfig FileViewSource::config(Bytes file,Bytes cap,bool retain) noexcept {
    ViewConfig cfg{file,cap,{},{},retain};
#if defined(_WIN32)
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    cfg.page=Bytes{static_cast<Count>(info.dwPageSize)};
    cfg.granularity=Bytes{static_cast<Count>(info.dwAllocationGranularity)};
#elif defined(__unix__) || defined(__APPLE__)
    const auto size=sysconf(_SC_PAGESIZE);
    if (size>0) cfg.granularity=cfg.page=Bytes{static_cast<Count>(size)};
#endif
    return cfg;
}
bool FileViewSource::ready() const noexcept {
#if defined(_WIN32)
    return handle!=0 && handle!=-1;
#elif defined(__unix__) || defined(__APPLE__)
    return handle>=0 && std::in_range<int>(handle);
#else
    return false;
#endif
}
const std::uint8_t* FileViewSource::map(Segment area) noexcept {
    if (!ready() || !area.length || area.length>addressable) return nullptr;
    const auto size=static_cast<std::size_t>(area.length);
#if defined(_WIN32)
    auto* raw=MapViewOfFile(reinterpret_cast<HANDLE>(handle),FILE_MAP_READ,
                            static_cast<DWORD>(area.start>>32U),static_cast<DWORD>(area.start),size);
    return static_cast<const std::uint8_t*>(raw);
#elif defined(__unix__) || defined(__APPLE__)
    if (!std::in_range<off_t>(area.start)) return nullptr;
    auto* raw=mmap(nullptr,size,PROT_READ,MAP_SHARED,static_cast<int>(handle),static_cast<off_t>(area.start));
    if (raw==MAP_FAILED) return nullptr;
    if (!raw) { static_cast<void>(munmap(raw,size)); return nullptr; }
    return static_cast<const std::uint8_t*>(raw);
#else
    static_cast<void>(size);
    return nullptr;
#endif
}
bool FileViewSource::unmap(const std::uint8_t* p,Segment area) noexcept {
#if defined(_WIN32)
    static_cast<void>(area);
    return UnmapViewOfFile(p)!=0;
#elif defined(__unix__) || defined(__APPLE__)
    return munmap(const_cast<std::uint8_t*>(p),static_cast<std::size_t>(area.length))==0;
#else
    static_cast<void>(p);
    static_cast<void>(area);
    return false;
#endif
}
} // namespace nexus::next::v1

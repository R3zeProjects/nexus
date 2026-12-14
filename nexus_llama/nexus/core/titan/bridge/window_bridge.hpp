#pragma once
#include "llama-ext.h"
#include <ggml-nexus-profile.h>
#include <ggml.h>
#include <nlohmann/json.hpp>
#include <cstring>
#include <string>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif
#ifdef NEXT_BITS
#include "nexus_next/index_tree.hpp"
#else
#include "nexus_next/index_hash.hpp"
#endif

namespace nexus::next::native {
namespace windows_api=::nexus::next::v1;
#ifdef NEXT_BITS
using ViewIndex=windows_api::TreeViews;
#else
using ViewIndex=windows_api::HashViews;
#endif

class WeightWindow final {
    using Count=windows_api::Count;
    using Bytes=windows_api::Bytes;
    using Error=windows_api::ViewError;
    using Source=windows_api::FileViewSource;
    using Matrix=windows_api::ViewMatrix;
    using Window=windows_api::FileWindow<Source,ViewIndex>;
    std::uintptr_t origin_;
    Window window_;
    [[nodiscard]] static Bytes bytes(std::size_t n) noexcept { return Bytes{static_cast<Count>(n)}; }
    [[nodiscard]] bool geometry(const ggml_tensor* tensor,Matrix& shape) const noexcept {
        if (!tensor || !tensor->data || tensor->ne[0]<=0 || tensor->ne[1]<=0 || tensor->ne[2]<=0 ||
            tensor->type<0 || tensor->type>=GGML_TYPE_COUNT) return false;
        const auto address=reinterpret_cast<std::uintptr_t>(tensor->data);
        if (address<origin_) return false;
        const auto block=ggml_blck_size(tensor->type);
        if (block<=0 || tensor->ne[0]%block) return false;
        const auto width=static_cast<Count>(tensor->ne[0]/block);
        const auto unit=ggml_type_size(tensor->type);
        if (!unit || width>std::numeric_limits<std::size_t>::max()/unit || tensor->nb[1]!=width*unit)
            return false;
        shape={Bytes{static_cast<Count>(address-origin_)},bytes(tensor->nb[1]),bytes(tensor->nb[2]),
               static_cast<Count>(tensor->ne[1]),static_cast<Count>(tensor->ne[2])};
        return true;
    }
    [[nodiscard]] const std::uint8_t* const* select(const ggml_tensor* w,const ggml_tensor* ids) noexcept {
        Matrix shape;
        if (!geometry(w,shape) || !ids || !ids->data || ids->type!=GGML_TYPE_I32 ||
            ids->ne[0]<=0 || ids->ne[1]<=0) {
            window_.reject_input(Error::layout);
            return nullptr;
        }
        windows_api::IdShape grid{static_cast<Count>(ids->ne[0]),static_cast<Count>(ids->ne[1]),
                                   bytes(ids->nb[0]),bytes(ids->nb[1])};
        const auto size=windows_api::id_extent(grid);
        if (!size) { window_.reject_input(size.error()); return nullptr; }
        // Граница по геометрии, фактическое хранилище предоставляет проверенный узел ggml.
        auto table=window_.routed(shape,{grid,{static_cast<const std::byte*>(ids->data),*size}});
        return table ? *table : nullptr;
    }
    [[nodiscard]] const std::uint8_t* dense(const ggml_tensor* w) noexcept {
        if (!w || w->ne[2]!=1 || w->ne[3]!=1) {
            window_.reject_input(Error::dense_layout,false);
            return nullptr;
        }
        Matrix shape;
        if (!geometry(w,shape)) { window_.reject_input(Error::layout); return nullptr; }
        const auto view=window_.dense(shape);
        return view ? *view : nullptr;
    }
public:
    WeightWindow(llama_nexus_view_source src,std::size_t cap,bool anchor=false)
        : origin_(reinterpret_cast<std::uintptr_t>(src.origin)),
          window_(Source::config(bytes(src.bytes),bytes(cap),anchor),Source{src.handle}) {
        if (!origin_) throw std::runtime_error(windows_api::view_reason(Error::unavailable));
    }
    WeightWindow(const WeightWindow&)=delete;
    WeightWindow& operator=(const WeightWindow&)=delete;
    WeightWindow(WeightWindow&&)=delete;
    WeightWindow& operator=(WeightWindow&&)=delete;
    ~WeightWindow()=default;
    static const std::uint8_t* const* lookup(void* self,const ggml_tensor* w,const ggml_tensor* ids) noexcept {
        return self?static_cast<WeightWindow*>(self)->select(w,ids):nullptr;
    }
    static const std::uint8_t* dense_lookup(void* self,const ggml_tensor* w) noexcept {
        return self?static_cast<WeightWindow*>(self)->dense(w):nullptr;
    }
    [[nodiscard]] const char* last_error() const noexcept { return windows_api::view_reason(window_.error()); }
    void clear_error() noexcept { window_.clear_error(); }
    [[nodiscard]] std::string dense_error() const {
        std::string result=last_error()?last_error():"dense_window_unknown";
        if (result.starts_with("expert_")) result.replace(0,7,"dense_");
        if (window_.error()==Error::too_small)
            result+=":min_bytes="+std::to_string(window_.report().required_peak);
        return result;
    }
    [[nodiscard]] nlohmann::json status() const {
        const auto q=window_.config();
        const auto s=window_.report();
        return {{"scope","selected CPU weight-only expert file views; not RSS, physical cache or disk IO"},
            {"product_peak_required_bytes",s.required_peak},{"admission_rejections",s.rejected},
            {"policy",q.retain?"anchor":"legacy"},{"anchor_hits",s.anchor_hits},
            {"anchor_bytes",s.anchor_bytes},{"anchor_charged_bytes",s.anchor_charge},
            {"anchor_fallbacks",s.anchor_fallbacks},{"requested_bytes",s.requested_bytes},
            {"hit_bytes",s.hit_bytes},{"opened_bytes",s.opened_bytes},{"evicted_bytes",s.evicted_bytes},
            {"opened_charged_bytes",s.opened_charged},{"hit_charged_bytes",s.hit_charged},
            {"evicted_charged_bytes",s.evicted_charged},{"map_evict_ns",s.open_ns},
            {"limit_bytes",q.capacity.count()},{"live_bytes",s.live},{"peak_bytes",s.peak},
            {"page_bytes",q.page.count()},{"alignment_bytes",q.granularity.count()},
            {"calls",s.calls},{"selected",s.selected},{"hits",s.hits},{"sketch_bytes",windows_api::sketch_cells},
            {"non_lru_evictions",s.rescued},{"opened",s.opened},{"evicted",s.evicted},
            {"failures",s.failures},{"live_views",s.views}};
    }
};
static_assert(std::is_convertible_v<decltype(&WeightWindow::lookup),nx_expert_lookup_v1>);
static_assert(std::is_convertible_v<decltype(&WeightWindow::dense_lookup),nx_dense_lookup_v1>);
} // namespace nexus::next::native

namespace nx { using ExpertWindow=::nexus::next::native::WeightWindow; }

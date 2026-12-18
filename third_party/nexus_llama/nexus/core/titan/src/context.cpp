#include "nexus_next/context.hpp"
#include "nexus_next/checked_bounds.hpp"
#include <limits>

namespace nexus::next::v1 {
namespace { using E=ContextFault; using C=CacheType; }
std::string_view context_reason(ContextFault code) noexcept {
    switch (code) {
    case E::geometry: return "invalid_batch_geometry";
    case E::draft: return "window_exceeds_selected_context";
    case E::threads: return "invalid_threads";
    case E::type: return "invalid_kv_type";
    case E::unpaired: return "use_paired_f32_kv";
    case E::strict: return "weight_only_requires_native_cpu";
    case E::strict_kv: return "weight_only_requires_f32_kv";
    case E::float_kv: return "float_only_requires_f32_kv";
    case E::device: return "invalid_context_device";
    case E::top1: return "graph_top1_requires_cpu_or_vulkan";
    case E::expert: return "invalid_expert_cache";
    case E::share: return "cpu_share_requires_expert_cache";
    case E::pages: return "invalid_kv_page_policy";
    case E::demand_mode: return "kv_demand_requires_keep_weights";
    case E::demand_unavailable: return "kv_demand_unavailable";
    case E::telemetry: return "invalid_kv_page_counts";
    case E::overflow: return "kv_page_bytes_overflow";
    case E::failed: return "context_load_failed";
    case E::vk_rejected: return "context_load_failed:vk_budget";
    case E::mismatch: return "context_readback_mismatch";
    case E::policy: return "invalid_context_capacity_policy";
    case E::control: return "context_control_failed";
    }
    return "unknown_context_error";
}

ContextResult<ContextPlan> context_detail::resolve(ContextRequest q) noexcept {
    const auto& g=q.frame;
    if (g.context<1 || g.context>1048576 || g.batch<1 || g.batch>65536 || g.batch>g.context ||
        g.micro<1 || g.micro>g.batch) return std::unexpected(E::geometry);
    if (g.draft<0 || g.draft>31 || g.draft>=g.micro) return std::unexpected(E::draft);
    if (q.threads.token<1 || q.threads.token>512 || q.threads.batch<1 || q.threads.batch>512)
        return std::unexpected(E::threads);
    if (q.mode.device>DeviceClass::other_gpu) return std::unexpected(E::device);
    const bool gpu=q.mode.device!=DeviceClass::cpu;
    if (q.mode.graph && q.mode.device==DeviceClass::other_gpu) return std::unexpected(E::top1);
    const auto [k,v]=q.kv.pair;
    if (k>C::q4_0 || v>C::q4_0) return std::unexpected(E::type);
    if (q.mode.strict && (q.mode.float_only || gpu || g.draft)) return std::unexpected(E::strict);
    const bool precise=k==C::f32 && v==C::f32;
    if (q.mode.strict && !precise) return std::unexpected(E::strict_kv);
    if (q.mode.float_only && !precise) return std::unexpected(E::float_kv);
    if ((k==C::f32)!=(v==C::f32)) return std::unexpected(E::unpaired);
    const auto flash=v==C::f32 ? FlashMode::disabled :
                     v==C::f16 ? FlashMode::automatic : FlashMode::enabled;
    const auto& ex=q.experts;
    if (ex.size.count()>1048576 || (ex.split && !gpu) || (ex.size.count() && !ex.split))
        return std::unexpected(E::expert);
    if (ex.share<0 || ex.share>100 || (ex.share && !ex.size.count())) return std::unexpected(E::share);
    const auto limit=to_bytes(ex.size);
    if (!limit || limit->count()>std::numeric_limits<std::size_t>::max()) return std::unexpected(E::expert);
    if (q.kv.pages>PageMode::eager) return std::unexpected(E::pages);
    const bool mandatory=q.kv.pages==PageMode::demand;
    if (mandatory && !q.mode.strict) return std::unexpected(E::demand_mode);
    const PagePolicy pages{q.mode.strict && !gpu && q.kv.pages!=PageMode::eager,mandatory,Bytes{4*units_per_mib}};
    const auto rollback=q.mode.stateful ? static_cast<std::uint32_t>(g.draft) : 0U;
    return ContextPlan{q,{0,static_cast<std::uint32_t>(g.draft+1),rollback},pages,*limit,flash};
}

ContextResult<void> check_pages(const ContextPlan& p,PageStats observed) noexcept {
    const auto [mapped,fallback,buffers,small]=observed;
    if (p.pages.demand && (!mapped.count() || fallback.count())) return std::unexpected(E::demand_unavailable);
    if ((!p.pages.active && observed!=PageStats{}) || (bool(mapped.count())!=bool(buffers)) ||
        small>buffers || buffers>mapped.count()) return std::unexpected(E::telemetry);
    if (!CheckedBounds::add_count(mapped.count(),fallback.count())) return std::unexpected(E::overflow);
    return {};
}
ContextResult<void> check_actual(const ContextPlan& plan,ContextActual actual) noexcept {
    const auto& s=actual.shape;
    if (s.capacity!=plan.shape.capacity || s.per_sequence!=s.capacity ||
        s.batch!=static_cast<std::uint32_t>(plan.input.frame.batch) ||
        s.micro!=static_cast<std::uint32_t>(plan.input.frame.micro) ||
        s.sequences!=1 || actual.threads!=plan.input.threads ||
        (actual.rollback!=0 && actual.rollback!=plan.shape.rollback))
        return std::unexpected(E::mismatch);
    return {};
}
} // namespace nexus::next::v1

#include "nexus_next/layer_plan.hpp"
#include "nexus_next/checked_bounds.hpp"
#include <charconv>
#include <cmath>

namespace nexus::next::v1 {
namespace {
using E=PlanFault;
using R=PayloadRole;
bool combine(Bytes& target,Bytes delta) noexcept {
    auto updated=CheckedBounds::add_count(target.count(),delta.count());
    if (!updated) return false;
    target=Bytes{*updated};
    return true;
}
} // namespace

std::string_view plan_reason(PlanFault error) noexcept {
    switch (error) {
    case E::geometry: return "invalid_layer_count";
    case E::splits: return "invalid_device_split_points";
    case E::expert_options: return "expert placement requires ordinary single-GPU Qwen4Exp with a weight cap";
    case E::expert_geometry: return "invalid expert tensor geometry";
    case E::tensor_split: return "--nexus-vram does not support tensor split mode";
    case E::budget: return "invalid_layer_budget";
    case E::overflow: return "layer_weight_bytes_overflow";
    case E::allocation: return "could not initialize the Nexus placement planner";
    case E::invalid_policy: return "invalid_placement_policy_result";
    case E::callback: return "layer_placement_callback_failed";
    }
    return "unknown_layer_plan_error";
}

WeightLabel classify_weight(std::string_view name,int blocks) noexcept {
    if (blocks<0 || blocks>max_model_layers) return {};
    if (name.starts_with("blk.")) {
        const auto* last=name.data()+name.size();
        int index=-1;
        const auto [pos,ec]=std::from_chars(name.data()+4,last,index);
        if (ec!=std::errc{} || pos==last || *pos!='.' || index<0 || index>=blocks) return {};
        const auto suffix=std::string_view{pos,last};
        const bool expert=suffix==".ffn_up_exps.weight" || suffix==".ffn_gate_exps.weight" ||
            suffix==".ffn_gate_up_exps.weight" || suffix==".ffn_down_exps.weight";
        return {expert ? R::expert : R::layer,index};
    }
    if (name.starts_with("output.") || name.starts_with("output_norm.") || name.starts_with("output_hc_"))
        return {R::output,blocks};
    if (name=="token_embd.weight") return {R::embedding,blocks};
    return {};
}

namespace layer_detail {
PlanResult<void> validate(const LayerRequest& q) noexcept {
    const auto [blocks,active,slots]=q.count;
    if (blocks<0 || blocks>max_model_layers || active<0 || active>blocks || slots<0 ||
        (q.mode.mtp && active!=blocks)) return std::unexpected(E::geometry);
    if (q.points.size()>static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return std::unexpected(E::splits);
    float boundary=0.F;
    for (const float point : q.points) {
        if (!std::isfinite(point) || point<boundary || point>1.F) return std::unexpected(E::splits);
        boundary=point;
    }
    if (!q.points.empty() && boundary!=1.F) return std::unexpected(E::splits);
    if (q.mode.split) {
        if (!q.mode.qwen4exp || q.points.size()!=1 || !q.ceiling || !q.ceiling->count() ||
            q.mode.mtp || q.mode.tensor || q.mode.overrides || q.hook.call)
            return std::unexpected(E::expert_options);
        if (!active) return std::unexpected(E::expert_geometry);
    }
    if (q.ceiling && !q.points.empty() && q.mode.tensor) return std::unexpected(E::tensor_split);
    return {};
}
PlanResult<void> pack_weights(std::span<LayerSlot> rows,std::span<const NamedWeight> weights) noexcept {
    if (rows.empty() || rows.size()>static_cast<std::size_t>(max_model_layers+1))
        return std::unexpected(E::geometry);
    const int blocks=static_cast<int>(rows.size()-1);
    Bytes tied{};
    bool independent=false;
    for (const auto& weight : weights) {
        const auto [role,index]=classify_weight(weight.name,blocks);
        if (role==R::other) continue;
        if (role==R::embedding) { tied=weight.bytes; continue; }
        auto& row=rows[static_cast<std::size_t>(index)];
        if (!combine(row.total,weight.bytes)) return std::unexpected(E::overflow);
        if (role==R::expert && !combine(row.experts,weight.bytes)) return std::unexpected(E::overflow);
        if (weight.name=="output.weight") independent=true;
    }
    if (!independent && !combine(rows.back().total,tied)) return std::unexpected(E::overflow);
    return {};
}
PlanResult<void> assign(LayerPlan& plan,const LayerRequest& q,int eligible) noexcept {
    const auto head=q.count.blocks;
    const auto active=q.count.active;
    const int slots=head+1-eligible;
    for (int i=0; i<=head; ++i) {
        auto& row=plan.rows[static_cast<std::size_t>(i)];
        bool candidate=i>=eligible;
        if (q.hook.call) {
            try {
                candidate=q.hook.call(i,row.total.count(),q.hook.opaque)==0;
            } catch (...) {
                return std::unexpected(E::callback);
            }
        }
        if (!candidate || q.points.empty()) continue;
        auto requested=row.total;
        if (plan.tail) {
            const auto [first,pack]=*plan.tail;
            if (i==head ? first>active : (i<first || i>=active)) continue;
            if (q.mode.split && i!=head) {
                if (!row.experts.count() || row.experts>=row.total) return std::unexpected(E::expert_geometry);
                if (i<pack) {
                    requested=Bytes{requested.count()-row.experts.count()};
                    row.host_experts=true;
                }
            }
        }
        if (q.ceiling && (!requested.count() || requested.count()>q.ceiling->count()-plan.used.count())) {
            if (plan.tail) return std::unexpected(E::invalid_policy);
            continue;
        }
        if (!combine(plan.used,requested)) return std::unexpected(E::overflow);
        row.assigned=requested;
        if (q.hook.call) {
            row.device=0;
        } else {
            const float share=static_cast<float>(i-eligible)/static_cast<float>(slots);
            const auto start=q.points.begin();
            const auto found=std::upper_bound(start,q.points.end(),share);
            if (found==q.points.end()) return std::unexpected(E::splits);
            row.device=static_cast<int>(found-start);
        }
    }
    return {};
}
} // namespace layer_detail
} // namespace nexus::next::v1

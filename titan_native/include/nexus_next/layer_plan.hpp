#pragma once
#include "nexus_next/budget.hpp"
#include <algorithm>
#include <optional>
#include <span>
#include <vector>

namespace nexus::next::v1 {
inline constexpr int max_model_layers=512; // pinned fork
enum class PlanFault : std::uint8_t {
    geometry, splits, expert_options, expert_geometry, tensor_split, budget, overflow, allocation,
    invalid_policy, callback
};
template<class T> using PlanResult=std::expected<T,PlanFault>;
[[nodiscard]] std::string_view plan_reason(PlanFault) noexcept;

struct NamedWeight final { std::string_view name; Bytes bytes; };
enum class PayloadRole : std::uint8_t { other, layer, expert, output, embedding };
struct WeightLabel final {
    PayloadRole role{};
    int index=-1;
    constexpr bool operator==(const WeightLabel&) const noexcept=default;
};
[[nodiscard]] WeightLabel classify_weight(std::string_view name, int blocks) noexcept;

struct BlockCounts final { int blocks{},active{},slots{}; };
struct LayerModes final { bool qwen4exp{},split{},mtp{},tensor{},overrides{}; };
struct PlacementHook final {
    using Function=int (*)(std::int32_t,Count,void*);
    Function call=nullptr;
    void* opaque=nullptr;
};
struct LayerRequest final {
    BlockCounts count;
    LayerModes mode{};
    std::span<const float> points{};
    std::optional<Bytes> ceiling{};
    PlacementHook hook{};
    [[nodiscard]] bool tracked() const noexcept { return ceiling.has_value() || hook.call!=nullptr; }
};
struct LayerSlot final {
    Bytes total{},experts{},assigned{};
    int device=-1;
    bool host_experts=false;
    constexpr bool operator==(const LayerSlot&) const noexcept=default;
};
struct Cuts final {
    int dense,pack;
    constexpr bool operator==(const Cuts&) const noexcept=default;
};
struct TailRequest final { int active,eligible; Bytes ceiling; bool split; };
struct LayerPlan final {
    std::vector<LayerSlot> rows;
    Bytes used{};
    std::optional<Cuts> tail{};
    bool tracked=false;
    [[nodiscard]] int device(std::size_t i) const { return rows.empty() ? -1 : rows.at(i).device; }
    [[nodiscard]] bool keep_host(std::string_view name) const noexcept {
        if (rows.empty() || !tail) return false;
        const auto label=classify_weight(name,static_cast<int>(rows.size()-1));
        return label.role==PayloadRole::expert && rows[static_cast<std::size_t>(label.index)].host_experts;
    }
    bool operator==(const LayerPlan&) const=default;
};

template<class T>
concept TailV1=requires {
    requires T::version==1;
    requires std::same_as<decltype(&T::choose),
        PlanResult<Cuts> (*)(std::span<const LayerSlot>,TailRequest) noexcept>;
};

namespace layer_detail {
[[nodiscard]] PlanResult<void> validate(const LayerRequest&) noexcept;
[[nodiscard]] PlanResult<void> pack_weights(std::span<LayerSlot>,std::span<const NamedWeight>) noexcept;
[[nodiscard]] PlanResult<void> assign(LayerPlan&,const LayerRequest&,int eligible) noexcept;
[[nodiscard]] constexpr bool tail_shape(std::span<const LayerSlot> rows,TailRequest r) noexcept {
    return !rows.empty() && rows.size()<=static_cast<std::size_t>(max_model_layers+1) &&
           r.active>=int(r.split) && static_cast<std::size_t>(r.active)<rows.size() &&
           r.eligible>=0 && static_cast<std::size_t>(r.eligible)<=rows.size();
}
} // namespace layer_detail

/// Сначала конструкция и проверки, затем единственный проход обратных вызовов.
/// Пустой результат без учёта и без устройств означает неограниченный CPU-путь.
template<TailV1 Policy>
[[nodiscard]] PlanResult<LayerPlan> plan_layers(const LayerRequest& q,
                                              std::span<const NamedWeight> weights) noexcept {
    if (const auto ok=layer_detail::validate(q); !ok) return std::unexpected(ok.error());
    LayerPlan plan;
    plan.tracked=q.tracked();
    if (!plan.tracked && q.points.empty()) return plan;
    const auto size=q.count.blocks+1;
    const int eligible=size-std::min(q.count.slots,size);
    try {
        plan.rows.resize(static_cast<std::size_t>(size));
    } catch (const std::bad_alloc&) {
        return std::unexpected(PlanFault::allocation);
    }
    if (plan.tracked) {
        const auto packed=layer_detail::pack_weights(plan.rows,weights);
        if (!packed) return std::unexpected(packed.error());
    }
    const auto active=q.count.active;
    if (q.mode.qwen4exp && !q.hook.call && q.points.size()==1 && q.ceiling) {
        const auto pick=Policy::choose(plan.rows,{active,eligible,*q.ceiling,q.mode.split});
        if (!pick) return std::unexpected(pick.error());
        const auto [first,pack]=*pick;
        const bool valid=first==active+1 ? pack==active :
            first>=std::min(eligible,active) && first<=active && pack>=first &&
            pack<=active && (q.mode.split || pack==active) && eligible<size;
        if (!valid) return std::unexpected(PlanFault::invalid_policy);
        plan.tail=*pick;
    }
    if (auto result=layer_detail::assign(plan,q,eligible); !result) return std::unexpected(result.error());
    return plan;
}
} // namespace nexus::next::v1

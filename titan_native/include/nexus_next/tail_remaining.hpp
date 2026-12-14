#pragma once
#include "nexus_next/layer_plan.hpp"

namespace nexus::next::v1 {
/// A. Держим оставшуюся ёмкость, не вычисляя сумму с заведомым риском переполнения.
struct TailRemaining final {
    static constexpr int version=1;
    [[nodiscard]] static PlanResult<Cuts> choose(std::span<const LayerSlot> rows,TailRequest q) noexcept {
        if (!layer_detail::tail_shape(rows,q)) return std::unexpected(PlanFault::geometry);
        const auto head=rows.back().total.count();
        auto left=q.ceiling.count();
        if (static_cast<std::size_t>(q.eligible)==rows.size() || !head || left<head)
            return Cuts{q.active+1,q.active};
        left-=head;
        Cuts answer{q.active,q.active};
        while (answer.dense>q.eligible) {
            const auto& row=rows[static_cast<std::size_t>(answer.dense-1)];
            if (q.split && (!row.experts.count() || row.experts>=row.total))
                return std::unexpected(PlanFault::expert_geometry);
            const auto cost=row.total.count()-(q.split ? row.experts.count() : Count{0});
            if (!cost || cost>left) break;
            left-=cost;
            --answer.dense;
        }
        if (q.split) {
            while (answer.pack>answer.dense) {
                const auto next=rows[static_cast<std::size_t>(answer.pack-1)].experts.count();
                if (next>left) break;
                left-=next;
                --answer.pack;
            }
        }
        return answer;
    }
};
static_assert(TailV1<TailRemaining>);
} // namespace nexus::next::v1

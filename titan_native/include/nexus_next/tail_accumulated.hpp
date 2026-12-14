#pragma once
#include "nexus_next/layer_plan.hpp"
#include "nexus_next/checked_bits.hpp"

namespace nexus::next::v1 {
/// B. Допуск проверяется по накопленной сумме через модуль N00; переполнение не вмещается.
struct TailAccumulated final {
    static constexpr int version=1;
    [[nodiscard]] static PlanResult<Cuts> choose(std::span<const LayerSlot> rows,TailRequest q) noexcept {
        if (!layer_detail::tail_shape(rows,q)) return std::unexpected(PlanFault::geometry);
        Count used=0;
        const auto take=[&](Count delta) noexcept {
            const auto sum=CheckedBits::add_count(used,delta);
            if (!delta || !sum || *sum>q.ceiling.count()) return false;
            used=*sum;
            return true;
        };
        if (static_cast<std::size_t>(q.eligible)==rows.size() || !take(rows.back().total.count()))
            return Cuts{q.active+1,q.active};
        int first=q.active;
        for (int i=q.active-1; i>=q.eligible; --i) {
            const auto& row=rows[static_cast<std::size_t>(i)];
            const auto pack=q.split ? row.experts.count() : Count{0};
            const auto total=row.total.count();
            if (q.split && (pack==0 || pack>=total)) return std::unexpected(PlanFault::expert_geometry);
            if (!take(total-pack)) break;
            first=i;
        }
        int packs=q.active;
        if (q.split) {
            for (int k=q.active-1; k>=first; --k) {
                if (!take(rows[static_cast<std::size_t>(k)].experts.count())) break;
                packs=k;
            }
        }
        return Cuts{first,packs};
    }
};
static_assert(TailV1<TailAccumulated>);
} // namespace nexus::next::v1

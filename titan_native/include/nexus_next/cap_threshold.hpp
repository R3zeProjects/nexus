#pragma once
#include "nexus_next/budget.hpp"
#include "nexus_next/checked_bits.hpp"

namespace nexus::next::v1 {
/// B: проверяем сумму необходимых границ; в сомнительном случае не выдаём.
struct CapThreshold final {
    static constexpr int version = 1;

    [[nodiscard]] static constexpr MiB cap(MiB request, MiB free, MiB reserve, MiB scratch) noexcept {
        const auto barriers = CheckedBits::add_count(reserve.count(), scratch.count());
        if (!barriers || *barriers >= free.count()) return {};
        const auto all = CheckedBits::add_count(*barriers, request.count());
        if (all && *all <= free.count()) return request;
        return MiB{free.count() - *barriers};
    }
    [[nodiscard]] static constexpr Bytes host(HostMemory h) noexcept {
        if (!check_host(h)) return {};
        const Count room = h.available.count() - h.reserve.count();
        if (h.working.count()) {
            const auto peak = CheckedBits::add_count(h.rss.count(), room);
            if (!peak || *peak > h.working.count()) return Bytes{h.working.count() - h.rss.count()};
        }
        return Bytes{room};
    }
};
static_assert(CapV1<CapThreshold>);
} // namespace nexus::next::v1

#pragma once
#include "nexus_next/budget.hpp"
#include <algorithm>

namespace nexus::next::v1 {
/// A: каждый остаток проверяется до вычитания.
struct CapSubtract final {
    static constexpr int version = 1;

    [[nodiscard]] static constexpr MiB cap(MiB request, MiB free, MiB reserve, MiB scratch) noexcept {
        if (free <= reserve) return {};
        const Count residual = free.count() - reserve.count();
        if (residual <= scratch.count()) return {};
        return MiB{std::min(request.count(), residual - scratch.count())};
    }
    [[nodiscard]] static constexpr Bytes host(HostMemory h) noexcept {
        if (h.available <= h.reserve) return {};
        const Bytes available{h.available.count() - h.reserve.count()};
        if (!h.working.count()) return available;
        if (!h.rss.count() || h.rss >= h.working) return {};
        return std::min(available, Bytes{h.working.count() - h.rss.count()});
    }
};
static_assert(CapV1<CapSubtract>);
} // namespace nexus::next::v1

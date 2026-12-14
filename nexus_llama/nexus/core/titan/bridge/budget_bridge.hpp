#pragma once
#include "nexus_next/ledger.hpp"
#ifdef NEXT_BITS
#include "nexus_next/cap_threshold.hpp"
#else
#include "nexus_next/cap_subtract.hpp"
#endif
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace nexus::next::bridge {
namespace budget = ::nexus::next::v1;
#ifdef NEXT_BITS
using Cap = budget::CapThreshold;
#else
using Cap = budget::CapSubtract;
#endif
static_assert(budget::CapV1<Cap>);

[[nodiscard]] inline budget::MiB mib(int value) {
    if (value < 0) throw std::invalid_argument("out_of_range");
    return budget::MiB{static_cast<budget::Count>(value)};
}
[[nodiscard]] inline budget::Bytes bytes(int value) {
    const auto converted = budget::to_bytes(mib(value));
    if (!converted) throw std::invalid_argument("out_of_range");
    return *converted;
}

[[nodiscard]] inline int admitted_mib(int requested, budget::Count free,
                                      int reserve, int scratch, int experts) {
    const auto result = budget::admit_gpu<Cap>({mib(requested),mib(reserve),mib(scratch),mib(experts)},
                                              budget::Bytes{free});
    if (!result) throw std::runtime_error("gpu_admission");
    // Политика гарантирует actual <= requested, а requested исходно int.
    return static_cast<int>(result->actual.count());
}

[[nodiscard]] inline budget::HostMemory host(budget::Count available, budget::Count rss,
                                               int reserve, int working) {
    return {budget::Bytes{available},bytes(reserve),budget::Bytes{rss},bytes(working)};
}

[[nodiscard]] inline std::size_t room(budget::HostMemory input) noexcept {
    static_assert(sizeof(std::size_t) <= sizeof(budget::Count));
    const auto value = budget::host_room<Cap>(input).count();
    return static_cast<std::size_t>(std::min<budget::Count>(value, std::numeric_limits<std::size_t>::max()));
}
inline void check_host_limits(budget::HostMemory input) {
    const auto outcome = budget::check_host(input);
    if (!outcome) throw std::runtime_error(outcome.error() == budget::BudgetError::low_host_memory
                                          ? "low_host_memory" : "working_set_limit");
}

using AuditPool = std::optional<budget::Ledger>;
/// Единственный временный RAM-буфер audit_snapshots; архив и прочие кэши не входят.
[[nodiscard]] inline budget::Lease reserve_audit(AuditPool& pool, int states_mib,
        budget::BudgetClock::time_point observed, budget::Count available, budget::Count required) {
    if (!required) return {};
    if (!pool) {
        auto opened = budget::Ledger::open({{},bytes(states_mib),{}});
        if (!opened) throw std::bad_alloc{};
        pool.emplace(std::move(*opened));
    }
    const auto live = pool->used();
    if (!live || *live != budget::Charge{}) throw std::logic_error("snapshot_audit_memory");
    if (!pool->publish({{{},budget::Bytes{available},{}},observed,budget::Source::measured}))
        throw std::runtime_error("snapshot_audit_memory");
    auto lease = pool->claim({{},budget::Bytes{required},{}});
    if (!lease) throw std::runtime_error("snapshot_audit_memory");
    return std::move(*lease);
}
} // namespace nexus::next::bridge

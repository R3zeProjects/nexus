#pragma once
#include "nexus_next/routing.hpp"

namespace nexus::next::v1 {
/// A: возрастающий приоритет; при равенстве сохраняется первый элемент.
struct DeviceRank final {
    static constexpr int version = 1;
    [[nodiscard]] static DeviceResult select(DeviceIntent intent, DeviceList devices) noexcept {
        unsigned best = 0;
        std::size_t selected = 0;
        for (std::size_t i = 0; i < devices.size(); ++i) {
            const auto& d = devices[i];
            if (d.name.empty()) continue;
            unsigned rank = 0;
            if (!d.gpu && (!intent.budget || !intent.requires_gpu())) rank = 1;
            if (d.gpu && intent.budget) {
                if (!intent.pinned.empty()) rank = intent.pinned == d.name ? 3U : 0U;
                else rank = d.backend == "Vulkan" ? 3U : 2U;
            }
            if (rank > best) {
                best = rank;
                selected = i;
                if (best == 3) break;
            }
        }
        if (best >= 2) return DeviceRoute{selected,DeviceReason::gpu};
        if (best == 1) return DeviceRoute{selected,intent.budget ? DeviceReason::no_discrete_gpu_using_cpu
                                                                : DeviceReason::no_gpu_budget_using_cpu};
        const bool required = intent.budget && intent.requires_gpu();
        return std::unexpected(required ? DeviceError::requested_gpu_unavailable : DeviceError::missing_cpu_backend);
    }
};
static_assert(DevicePolicyV1<DeviceRank>);
} // namespace nexus::next::v1

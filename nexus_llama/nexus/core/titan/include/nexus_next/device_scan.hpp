#pragma once
#include "nexus_next/routing.hpp"

namespace nexus::next::v1 {
/// B: раздельный поиск в порядке допустимых предпочтений.
struct DeviceScan final {
    static constexpr int version = 1;
    [[nodiscard]] static DeviceResult select(DeviceIntent intent, DeviceList devices) noexcept {
        if (intent.budget) {
            if (intent.pinned.empty()) {
                for (std::size_t i=0; i<devices.size(); ++i) {
                    const auto& d = devices[i];
                    if (d.gpu && d.backend == "Vulkan" && !d.name.empty())
                        return DeviceRoute{i,DeviceReason::gpu};
                }
            }
            for (std::size_t i=0; i<devices.size(); ++i) {
                const auto& d = devices[i];
                if (!d.gpu || d.name.empty()) continue;
                if (intent.pinned.empty() || intent.pinned == d.name)
                    return DeviceRoute{i,DeviceReason::gpu};
            }
            if (intent.requires_gpu()) return std::unexpected(DeviceError::requested_gpu_unavailable);
        }
        for (std::size_t i=0; i<devices.size(); ++i) {
            if (!devices[i].gpu && !devices[i].name.empty()) {
                const auto why = intent.budget ? DeviceReason::no_discrete_gpu_using_cpu
                                               : DeviceReason::no_gpu_budget_using_cpu;
                return DeviceRoute{i,why};
            }
        }
        return std::unexpected(DeviceError::missing_cpu_backend);
    }
};
static_assert(DevicePolicyV1<DeviceScan>);
} // namespace nexus::next::v1

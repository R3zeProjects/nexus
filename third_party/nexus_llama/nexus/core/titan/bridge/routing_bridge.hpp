#pragma once
#include "nexus_next/routing.hpp"
#include "worker_bridge.hpp"
#include "llama-ext.h"
#include <stdexcept>
#include <utility>
#ifdef NEXT_BITS
#include "nexus_next/device_scan.hpp"
#else
#include "nexus_next/device_rank.hpp"
#endif

namespace nexus::next::bridge {
#ifdef NEXT_BITS
using DevicePolicy = contract::DeviceScan;
using FamilyCatalog = contract::IndexedFamilies;
#else
using DevicePolicy = contract::DeviceRank;
using FamilyCatalog = contract::Families;
#endif

[[noreturn]] inline void family_error(const contract::FamilyFailure& failure) {
    using Error = contract::FamilyError;
    switch (failure.error) {
    case Error::invalid_dispatch_rule: throw std::invalid_argument("invalid_dispatch_rule");
    case Error::duplicate_dispatch_architecture: throw std::invalid_argument("duplicate_dispatch_architecture");
    case Error::unsupported_noncausal_or_auxiliary_model:
        throw std::invalid_argument("unsupported_noncausal_or_auxiliary_model");
    case Error::unsupported_gguf_architecture: throw std::invalid_argument("unsupported_gguf_architecture");
    case Error::variant_mismatch: throw std::invalid_argument("variant_mismatch:"+failure.expected);
    }
    throw std::logic_error("unknown_family_error");
}

template<contract::RegistryV1 Rules, class Model>
class RegistryAdapter final {
    Rules rules_;
    explicit RegistryAdapter(Rules rules) : rules_(std::move(rules)) {}
public:
    RegistryAdapter() = default;
    static RegistryAdapter standard() { return RegistryAdapter{Rules::standard()}; }
    void add(contract::FamilyRule rule) {
        const auto status = rules_.add(std::move(rule));
        if (!status) family_error(status.error());
    }
    Json list() const {
        auto groups = Json::object();
        for (const auto& rule : rules_.rules()) groups[rule.name] = rule.architectures;
        return {{"event","variants"},{"families",std::move(groups)},{"fallbacks",{"state","moe","generic"}},
                {"selectors",{"auto","manual"}},{"backend_architecture_count",llama_arch_all().size()}};
    }
    contract::FamilyRule choose(const Model& model, const std::string& requested) const {
        const contract::Features flags{llama_arch_from_string(model.arch) != LLM_ARCH_UNKNOWN, model.causal,
                                       (model.flags & NX_ARCH_DIFFUSION) != 0, model.stateful(), model.experts != 0};
        auto decision = rules_.choose({model.arch, model.kind, flags}, requested);
        if (!decision) family_error(decision.error());
        return std::move(*decision);
    }
};

[[noreturn]] inline void device_error(contract::DeviceError error) {
    using Error = contract::DeviceError;
    switch (error) {
    case Error::requested_gpu_unavailable: throw std::invalid_argument("requested_gpu_unavailable");
    case Error::missing_cpu_backend: throw std::invalid_argument("missing_cpu_backend");
    case Error::device_requires_gpu_budget: throw std::invalid_argument("device_requires_gpu_budget");
    }
    throw std::logic_error("unknown_device_error");
}

/// Представления ссылаются только на неизменяемый снимок устройств и не покидают этот вызов.
template<class Config, class Device>
[[nodiscard]] Device route(Config& config, const std::vector<Device>& snapshot, Json& notes) {
    std::vector<contract::DeviceView> views;
    views.reserve(snapshot.size());
    for (const auto& item : snapshot) views.push_back({item.name, item.backend, item.gpu});
    const contract::DeviceIntent intent{config.gpu_mib != 0, config.device, config.needs_vulkan(),
                                       config.expert_split || config.experts_mib != 0, config.gpu_layers >= 0};
    const auto decision = contract::select_device<DevicePolicy>(intent, views);
    if (!decision) device_error(decision.error());
    const auto& selected = snapshot.at(decision->index);
    using Reason = contract::DeviceReason;
    switch (decision->reason) {
    case Reason::gpu:
        config.device = selected.name;
        break;
    case Reason::no_discrete_gpu_using_cpu:
        notes.push_back("no_discrete_gpu_using_cpu");
        config.gpu_mib = 0;
        break;
    case Reason::no_gpu_budget_using_cpu:
        notes.push_back("no_gpu_budget_using_cpu");
        break;
    }
    return selected;
}
} // namespace nexus::next::bridge

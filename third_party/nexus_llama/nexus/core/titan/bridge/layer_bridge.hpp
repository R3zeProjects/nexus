#pragma once
#include "llama-model-loader.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#ifdef NEXT_BITS
#include "nexus_next/tail_accumulated.hpp"
#else
#include "nexus_next/tail_remaining.hpp"
#endif
#include <set>
#include <stdexcept>
#include <string>

namespace nexus::next::native {
namespace api=::nexus::next::v1;
static_assert(LLAMA_MAX_LAYERS==api::max_model_layers);
#ifdef NEXT_BITS
using Suffix=api::TailAccumulated;
#else
using Suffix=api::TailRemaining;
#endif
[[noreturn]] inline void fail_plan(api::PlanFault error) {
    throw std::runtime_error(std::string{api::plan_reason(error)});
}

/// Обслуживает только вывод назначений загрузчика; C-менеджер других клиентов не меняется.
[[nodiscard]] inline api::LayerPlan layer_plan(llama_model_loader& ml, const llama_model_params& parameters,
        api::BlockCounts counts,std::span<const float> points,bool qwen4exp) {
    if (parameters.nexus_vram_mib<0) fail_plan(api::PlanFault::budget);
    api::LayerRequest q{counts,
        {qwen4exp,parameters.nexus_split_experts,parameters.nexus_split_experts ? false : ml.load_mtp,parameters.split_mode==LLAMA_SPLIT_MODE_TENSOR,
         parameters.tensor_buft_overrides!=nullptr},points,std::nullopt,
        {parameters.nexus_placement_callback,parameters.nexus_placement_context}};
    if (parameters.nexus_vram_mib>0) {
        auto limit=api::to_bytes(api::MiB{static_cast<api::Count>(parameters.nexus_vram_mib)});
        if (!limit) fail_plan(api::PlanFault::budget);
        q.ceiling=*limit;
    }
    try {
        std::vector<api::NamedWeight> tensors;
        if (q.tracked()) {
            tensors.reserve(ml.weights_map.size());
            for (const auto& [name,weight] : ml.weights_map) {
                if (api::classify_weight(name,counts.blocks).role==api::PayloadRole::other) continue;
                if (!weight.tensor) fail_plan(api::PlanFault::geometry);
                tensors.push_back({name,api::Bytes{static_cast<api::Count>(ggml_nbytes(weight.tensor))}});
            }
        }
        auto decision=api::plan_layers<Suffix>(q,tensors);
        if (!decision) fail_plan(decision.error());
        if (q.mode.split) {
            std::set<std::string> keep;
            for (const auto& tensor : tensors) {
                if (decision->keep_host(tensor.name)) keep.emplace(tensor.name);
            }
            ml.nexus_host_experts.swap(keep);
            LLAMA_LOG_INFO("%s: Nexus dense suffix %d, device expert suffix %d, active %d\n",
                           "load_tensors",decision->tail->dense,decision->tail->pack,counts.active);
        }
        return std::move(*decision);
    } catch (const std::bad_alloc&) {
        fail_plan(api::PlanFault::allocation);
    }
}
} // namespace nexus::next::native

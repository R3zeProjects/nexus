#pragma once
#include "routing_bridge.hpp"
#include <algorithm>
#include <type_traits>
#ifdef NEXT_BITS
#include "nexus_next/rows_blocks.hpp"
#else
#include "nexus_next/rows_threshold.hpp"
#endif

namespace nexus::next::bridge {
#ifdef NEXT_BITS
using Rows=contract::RowsBlocks;
#else
using Rows=contract::RowsThreshold;
#endif
using ExecutionPolicy=contract::Planner<Rows>;
static_assert(contract::ExecutionV1<ExecutionPolicy>);

template<contract::ExecutionMode T>
[[nodiscard]] T profile_mode(std::string_view text) {
    auto mode=contract::read_mode<T>(text);
    if (!mode) throw std::invalid_argument("invalid_execution_profile");
    return *mode;
}
[[nodiscard]] inline contract::MiB window_cap(int size) {
    if (size<0) throw std::invalid_argument("out_of_range");
    return contract::MiB{static_cast<contract::Count>(size)};
}

template<class Config>
[[nodiscard]] contract::ExecutionRequest request_profile(const Config& c) {
    contract::ExecutionRequest q;
    q.precision={profile_mode<contract::WeightMode>(c.weight_only),
        {profile_mode<contract::CacheType>(c.k_cache),profile_mode<contract::CacheType>(c.v_cache)},
        profile_mode<contract::Residual>(c.residual),c.float_only,c.repack};
    q.cpu={profile_mode<contract::FpLane>(c.fp_lane),profile_mode<contract::Stripes>(c.cpu_stripes),
           c.threads,c.threads_explicit,c.persistent_pool};
    q.generation={{c.ctx,c.batch,c.micro,c.draft},c.diagnose,c.stock_greedy,c.top1};
    q.gpu={c.vk_tile_head,c.expert_split,c.gpu_layers>=0,c.needs_vulkan()};
    q.windows={{window_cap(c.dense_window_mib),window_cap(c.expert_window_mib),window_cap(c.working_mib)},
               profile_mode<contract::MapPolicy>(c.map_policy),profile_mode<contract::DensePolicy>(c.dense_policy),
               profile_mode<contract::DecodePolicy>(c.decode_policy)};
    return q;
}

template<class Model>
[[nodiscard]] contract::ExecutionModel properties(const Model& m, contract::RoutePlan family) {
    return {{family,m.arch=="qwen4exp",m.stateful(),(m.flags&NX_ARCH_ROLLBACK)!=0,m.chat},
            {contract::Bytes{m.bytes},m.context,{m.experts,m.used},m.complete,m.quantized},
            m.histogram,m.row_counts,{m.output,m.f16_matrices!=0,m.excluded_layouts!=0}};
}

template<class Config>
void stage_profile(Config& c, const contract::ExecutionRequest& p) {
    c.ctx=p.generation.frame.context;
    c.batch=p.generation.frame.batch;
    c.micro=p.generation.frame.micro;
    c.top1=p.generation.graph;
    c.persistent_pool=p.cpu.pool;
    c.threads=p.cpu.threads;
    c.weight_only=contract::mode_name(p.precision.weights);
    c.fp_lane=contract::mode_name(p.cpu.lane);
    c.cpu_stripes=contract::mode_name(p.cpu.stripes);
    c.vk_tile_head=p.gpu.tile;
    c.expert_split=p.gpu.split;
    c.repack=p.precision.repack;
    c.map_policy=contract::mode_name(p.windows.mapping);
}

/// Функция сериализации не изменяет настройки. Model::describe остаётся входной зависимостью.
template<class Config, class Model, class Device>
[[nodiscard]] Json profile_json(const Config& c, const Model& m, const Device& selected,
                                const Device& cpu, contract::Count count) {
    return {{"requested",c.variant},{"architecture",m.arch},{"residual_mode",c.residual},
        {"dense_window_mib",c.dense_window_mib},{"dense_policy",c.dense_policy},{"decode_policy",c.decode_policy},
        {"map_policy",c.map_policy},{"expert_window_mib",c.expert_window_mib},{"weight_only",c.weight_only},
        {"activation_policy",c.weight_only!="off"?"f32_weight_dot":"backend_default"},
        {"k_cache",c.k_cache},{"v_cache",c.v_cache},{"float_only",c.float_only},{"fp_lane",c.fp_lane},
        {"fp_rows_per_tile",cpu.fp_rows},{"cpu_kernel_build",cpu.isa},{"cpu_features",cpu.features},
        {"eligible_matvec_tensors",count},{"backend",selected.backend},{"device",selected.name},
        {"gpu_mib",c.gpu_mib},{"vulkan_tiling",c.vk_tile_head},{"expert_split",c.expert_split},
        {"repack",c.repack},{"graph_top1",c.top1},{"pool_requested",c.persistent_pool},
        {"cpu_stripes",c.cpu_stripes},{"prefill_policy",c.prefill_policy},{"context",c.ctx},
        {"batch",c.batch},{"ubatch",c.micro},{"threads",c.threads},{"threads_batch",c.thread_batch},
        {"stateful",m.stateful()},{"metadata",m.describe()}};
}

template<class Config, class Model, class Device, class Registry>
[[nodiscard]] Json execute(Config& original, const Model& m, const std::vector<Device>& snapshot,
                           const Registry& registry) {
    static_assert(std::is_nothrow_move_assignable_v<Config> && std::is_nothrow_move_constructible_v<Json>);
    Config staged=original;
    const auto rule=registry.choose(m,staged.variant);
    auto notes=Json::array();
    const Device selected=route(staged,snapshot,notes);
    const Device missing{};
    const auto first=std::find_if(snapshot.begin(),snapshot.end(),[](const auto& dev){
        return !dev.gpu && !dev.name.empty();
    });
    const auto& cpu=first==snapshot.end() ? missing : *first;
    const contract::ExecutionDevice device{{cpu.stripes,cpu.isa,cpu.fp_rows,cpu.weight_mode},
                                            selected.gpu,selected.backend=="Vulkan",selected.tiled};
    const auto plan=contract::plan_execution<ExecutionPolicy>(request_profile(staged),properties(m,rule.plan),device);
    if (!plan) throw std::invalid_argument(std::string{contract::reason(plan.error().code)}+plan.error().detail);
    for (auto line : plan->notes.view()) notes.push_back(std::string{line});
    stage_profile(staged,plan->effective);
    auto out=profile_json(staged,m,selected,cpu,plan->candidates);
    out["variant"]=rule.name;
    out["reasons"]=std::move(notes);
    original=std::move(staged);
    return out;
}
} // namespace nexus::next::bridge

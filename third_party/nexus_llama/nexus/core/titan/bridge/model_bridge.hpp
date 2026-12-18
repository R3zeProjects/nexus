#pragma once
#include "nexus_next/placement_receipt.hpp"
#include "manifest_bridge.hpp"
#include "execution_bridge.hpp"
#include "llama-model.h"

namespace nexus::next::bridge {
/// Один синхронный вызов, без неявного повторного открытия при ошибке FILE*.
struct LlamaLoader final {
    static constexpr int version=1;
    using Resource=llama_model;
    nx::Limits& limits;
    ggml_backend_dev_t (&devices)[2];
    double& elapsed_ms;

    [[nodiscard]] contract::LoadResult<Resource*> acquire(std::FILE* source, const contract::LoadPlan& plan) {
        auto parameters=llama_model_default_params();
        devices[0]=limits.device;
        devices[1]=nullptr;
        parameters.devices=devices;
        parameters.n_gpu_layers=plan.layers;
        parameters.lazy_mode=LLAMA_LAZY_MODE_ON;
        parameters.use_extra_bufts=plan.control.repack;
        parameters.progress_callback=nx::Limits::progress;
        parameters.progress_callback_user_data=&limits;
        switch (plan.mapping) {
        case contract::Mapping::mmap: parameters.load_mode=LLAMA_LOAD_MODE_MMAP; break;
        case contract::Mapping::demand: parameters.load_mode=LLAMA_LOAD_MODE_MMAP_DEMAND; break;
        case contract::Mapping::views: parameters.load_mode=LLAMA_LOAD_MODE_MMAP_VIEWS; break;
        }
        if (limits.cfg.hybrid_expert_window_mib > 0) {
            parameters.load_mode=LLAMA_LOAD_MODE_MMAP_VIEWS;
            parameters.use_extra_bufts=false;
        }
        parameters.nexus_vram_mib=static_cast<std::int32_t>(plan.weights.count());
        parameters.nexus_split_experts=plan.control.split;
        parameters.load_mtp=limits.cfg.mtp_draft > 0;
        const auto start=nx::Clock::now();
        auto* raw=plan.entry==contract::Entry::inspected
            ? llama_model_load_from_file_ptr(source,parameters)
            : llama_model_load_from_file(limits.cfg.model.c_str(),parameters);
        elapsed_ms=nx::ms(start);
        return raw;
    }
    [[nodiscard]] contract::LoadResult<void> verify(Resource*) {
        limits.check();
        return {};
    }
    static void release(Resource* value) noexcept { llama_model_free(value); }
};
static_assert(contract::LoaderV1<LlamaLoader>);
using LoadedModel=contract::ModelLease<LlamaLoader>;

[[nodiscard]] inline contract::ModelRequest model_request(contract::Entry entry, const nx::Limits& limits) {
    const auto& c=limits.cfg;
    return {entry,profile_mode<contract::MapPolicy>(c.map_policy),
            {limits.device!=nullptr,c.expert_split,c.gpu_layers,window_cap(limits.actual_mib),window_cap(c.experts_mib)},
            c.repack,{c.weight_only!="off",c.expert_window_mib!=0 || c.dense_window_mib!=0}};
}
[[nodiscard]] inline LoadedModel load_model(contract::ModelSource source, contract::Entry entry,
        nx::Limits& limits, ggml_backend_dev_t (&devices)[2], double& elapsed) {
    LlamaLoader provider{limits,devices,elapsed};
    auto result=LoadedModel::begin(std::move(source),model_request(entry,limits),provider);
    if (!result) {
        if (result.error()==contract::LoadError::provider_failed) {
            if (const auto reason=limits.failure(); !reason.empty()) throw std::runtime_error(reason.data());
            if (limits.vk_rejected()) throw std::runtime_error("model_load_failed:vk_budget");
        }
        load_failure(result.error());
    }
    return std::move(*result);
}

[[nodiscard]] inline contract::BackingView backing(ggml_backend_buffer_type_t type) {
    if (!type) return {};
    auto* dev=ggml_backend_buft_get_device(type);
    const auto* label=ggml_backend_buft_name(type);
    if (!label) load_failure(contract::LoadError::resource_check);
    return {reinterpret_cast<std::uintptr_t>(type),label,
            dev && ggml_backend_dev_type(dev)==GGML_BACKEND_DEVICE_TYPE_GPU,ggml_backend_buft_is_host(type)};
}
struct ReadyPlacement final {
    Json buffers=Json::array(), layers=Json::array();
    contract::Count gpu_model{},gpu_all{},gpu_logical{};
};

/// Локальный адаптер к *фиксированной статической сборке*. Не ABI внешнего плагина.
[[nodiscard]] inline ReadyPlacement placement(const llama_model* model, const llama_context* context, bool graphics) {
    static_assert(sizeof(std::size_t)<=sizeof(contract::Count));
    ReadyPlacement output;
    const auto physical=llama_get_memory_breakdown(context);
    std::vector<contract::BufferView> buffers;
    buffers.reserve(physical.size());
    for (const auto& [type,sizes] : physical) {
        const auto location=backing(type);
        buffers.push_back({location,contract::Bytes{sizes.model},contract::Bytes{sizes.context},
                           contract::Bytes{sizes.compute}});
    }
    const auto& raw=llama_internal_get_tensor_map(model);
    std::vector<contract::WeightView> tensors;
    tensors.reserve(raw.size());
    for (const auto& [name,tensor] : raw) {
        if (!tensor || tensor->view_src) continue;
        auto* type=tensor->buffer ? ggml_backend_buffer_get_type(tensor->buffer) : nullptr;
        tensors.push_back({reinterpret_cast<std::uintptr_t>(tensor),false,name,backing(type),
                           contract::Bytes{ggml_nbytes(tensor)}});
    }
    const auto receipt=contract::account_model<Kernel>(graphics,buffers,tensors);
    if (!receipt) load_failure(receipt.error());
    for (const auto& row : buffers)
        output.buffers.push_back({{"buffer",std::string{row.backing.name}},{"gpu",row.backing.gpu()},
            {"model",row.model.count()},{"context",row.context.count()},{"compute",row.compute.count()}});
    for (const auto& row : receipt->weights)
        output.layers.push_back({{"group",row.group},{"buffer",row.buffer},{"gpu",row.gpu},
                                 {"bytes",row.size.count()}});
    output.gpu_model=receipt->gpu_model.count();
    output.gpu_all=receipt->gpu_all.count();
    output.gpu_logical=receipt->gpu_logical.count();
    return output;
}
} // namespace nexus::next::bridge

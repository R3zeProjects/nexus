#pragma once
#include "model_bridge.hpp"
#include <ggml-nexus-kv.h>
#ifdef NEXT_BITS
#include "nexus_next/capacity_blocks.hpp"
#else
#include "nexus_next/capacity_mask.hpp"
#endif

namespace nexus::next::bridge {
#ifdef NEXT_BITS
using ChosenCapacity=contract::CapacityBlocks;
#else
using ChosenCapacity=contract::CapacityMask;
#endif
struct KvSlot final {
    static constexpr int version=1;
    using State=ggml_nexus_kv_pages_v1;
    static State* exchange(State* s) noexcept { return ggml_nexus_kv_scope(s); }
};
[[nodiscard]] inline contract::PageMode read_pages(std::string_view mode) {
    using M=contract::PageMode;
    if (mode=="auto") return M::automatic;
    if (mode=="demand") return M::demand;
    if (mode=="eager") return M::eager;
    throw std::invalid_argument("invalid_kv_page_policy");
}
[[nodiscard]] inline contract::ContextRequest context_request(const llama_model* model, const nx::Limits& limits) {
    const auto& c=limits.cfg;
    using D=contract::DeviceClass;
    const auto device=!limits.device ? D::cpu :
        std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(limits.device)))=="Vulkan"
            ? D::vulkan : D::other_gpu;
    return {{c.ctx,c.batch,c.micro,std::max(c.draft,c.mtp_draft)},{c.threads,c.thread_batch},
        {device,c.top1,llama_model_is_recurrent(model) || llama_model_is_hybrid(model),c.weight_only!="off",c.float_only},
        {{profile_mode<contract::CacheType>(c.k_cache),profile_mode<contract::CacheType>(c.v_cache)},read_pages(c.kv_pages)},
        {window_cap(c.experts_mib),c.cpu_share,c.expert_split}};
}

struct LlamaContextProvider final {
    static constexpr int version=1;
    using Resource=llama_context;
    llama_model* model;
    nx::Limits& limits;
    double& elapsed_ms;

    [[nodiscard]] static ggml_type kv_type(contract::CacheType type) {
        using C=contract::CacheType;
        switch (type) {
        case C::f16: return GGML_TYPE_F16;
        case C::f32: return GGML_TYPE_F32;
        case C::q8_0: return GGML_TYPE_Q8_0;
        case C::q4_0: return GGML_TYPE_Q4_0;
        }
        throw std::invalid_argument("invalid_kv_type");
    }
    [[nodiscard]] static llama_context_params parameters(const contract::ContextPlan& p) {
        auto cp=llama_context_default_params();
        const auto& q=p.input;
        cp.n_ctx=static_cast<std::uint32_t>(q.frame.context);
        cp.n_batch=static_cast<std::uint32_t>(q.frame.batch);
        cp.n_ubatch=static_cast<std::uint32_t>(q.frame.micro);
        cp.n_threads=q.threads.token;
        cp.n_threads_batch=q.threads.batch;
        cp.n_seq_max=1;
        cp.n_outputs_max=cp.n_outputs_max_per_seq=p.shape.outputs;
        cp.n_rs_seq=p.shape.rollback;
        cp.nexus_top1=q.mode.graph;
        cp.no_perf=false;
        cp.type_k=kv_type(q.kv.pair.k);
        cp.type_v=kv_type(q.kv.pair.v);
        using F=contract::FlashMode;
        cp.flash_attn_type=p.flash==F::enabled ? LLAMA_FLASH_ATTN_TYPE_ENABLED :
            p.flash==F::disabled ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp.moe_cache_size=static_cast<std::size_t>(p.expert_bytes.count());
        cp.moe_cache_cpu_share=static_cast<float>(q.experts.share)/100.0F;
        cp.op_offload=cp.offload_kqv=p.offload();
        return cp;
    }
    [[nodiscard]] contract::ContextResult<Resource*> create(const contract::ContextPlan& p,contract::PageStats& observed) {
        auto cp=parameters(p);
        cp.nexus_n_expert_used=limits.cfg.experts_active;
        cp.nexus_n_expert_used_mid=limits.cfg.experts_active_mid;
        cp.nexus_moe_layer_stride=limits.cfg.moe_layer_stride;
        cp.moe_cache_promote_crf=limits.cfg.moe_promote_crf;
        KvSlot::State raw{};
        raw.minimum_bytes=p.pages.minimum.count();
        raw.require_demand=p.pages.demand;
        const auto start=nx::Clock::now();
        Resource* handle=nullptr;
        {
            contract::PageScope<KvSlot> scope{p.pages.active ? &raw : nullptr};
            handle=llama_init_from_model(model,cp);
        }
        elapsed_ms=nx::ms(start);
        observed={contract::Bytes{raw.mapped_bytes},contract::Bytes{raw.fallback_bytes},
                  raw.mapped_buffers,raw.no_hugepage_buffers};
        if (!handle && limits.vk_rejected()) return std::unexpected(contract::ContextFault::vk_rejected);
        return handle;
    }
    [[nodiscard]] contract::ContextResult<contract::ContextActual> observe(Resource* c) {
        return contract::ContextActual{{llama_n_ctx(c),llama_n_ctx_seq(c),llama_n_batch(c),llama_n_ubatch(c),
                                       llama_n_seq_max(c)},
                                      {llama_n_threads(c),llama_n_threads_batch(c)},llama_n_rs_seq(c)};
    }
    [[nodiscard]] contract::ContextResult<void> verify(Resource*) {
        limits.check();
        return {};
    }
    static void release(Resource* value) noexcept { llama_free(value); }
};
static_assert(contract::ContextProviderV1<LlamaContextProvider>);
using RunningContext=contract::ContextOwner<LlamaContextProvider>;

[[nodiscard]] inline RunningContext start_context(llama_model* model,nx::Limits& limits,double& elapsed) {
    LlamaContextProvider provider{model,limits,elapsed};
    auto result=RunningContext::open<ChosenCapacity>(context_request(model,limits),provider);
    if (!result) throw std::runtime_error(std::string{contract::context_reason(result.error())});
    return std::move(*result);
}
} // namespace nexus::next::bridge

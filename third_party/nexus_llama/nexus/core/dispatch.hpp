#pragma once
#include "limits.hpp"
#include "llama-ext.h"
#include <gguf.h>
#include <ggml-nexus-profile.h>
#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

// Selection is a policy decision. This never guesses an architecture from a
// filename, loads a model plugin, silently changes its quantization or calls
// an external service. The compiled llama/ggml kernels implement inference.
namespace nx::dispatch {
struct Model {
    std::string arch, kind, dominant, output;
    uint64_t bytes=0, head=0;
    uint32_t file_type=UINT32_MAX, context=0, blocks=0, width=0, experts=0, used=0, flags=0;
    bool complete=true, chat=false, quantized=false, causal=true;
    std::map<std::string,uint64_t> histogram, matvec_candidates;
    uint64_t excluded_layouts=0, f16_matrices=0;
    bool plain_float() const {
        return !histogram.empty() && std::all_of(histogram.begin(),histogram.end(),[](const auto & p) {
            return p.first=="f16" || p.first=="f32";
        });
    }
    uint64_t candidates(int threads) const {
        uint64_t count=0;
        for (const auto & x:row_counts) if (x>=threads*16) ++count;
        return count;
    }
    std::vector<int64_t> row_counts;
    bool stateful() const { return (flags&(NX_ARCH_HYBRID|NX_ARCH_RECURRENT))!=0; }
    JSON describe() const {
        return {{"architecture",arch},{"kind",kind},{"context_length",context},{"block_count",blocks},
            {"embedding_length",width},{"expert_count",experts},{"expert_used",used},{"chat_template",chat},
            {"f16_matrices",f16_matrices},{"fp16_or_fp32_only",plain_float()},
            {"recurrent",bool(flags&NX_ARCH_RECURRENT)},{"hybrid",bool(flags&NX_ARCH_HYBRID)},
            {"rollback_capable",bool(flags&NX_ARCH_ROLLBACK)},{"quantized",quantized},
            {"file_type",file_type==UINT32_MAX?JSON(nullptr):JSON(file_type)},
            {"matvec_candidates",matvec_candidates},{"excluded_quantized_layouts",excluded_layouts},{"dominant_type_by_bytes",dominant},{"bytes_by_type",histogram},{"tensor_bytes",bytes},
            {"output_type",output},{"output_bytes",head},{"payload_complete",complete}};
    }
};

inline Model inspect(const std::string & path) {
    // gguf metadata only. ctx=nullptr avoids allocating tensor data or an
    // inference graph. The real loader remains authoritative for support.
    std::unique_ptr<gguf_context,decltype(&gguf_free)> holder(gguf_init_from_file(path.c_str(),{true,nullptr}),gguf_free);
    auto * g=holder.get();
    if (!g) throw std::invalid_argument("invalid_gguf");
    auto get_string=[g](const std::string & key, const std::string & fallback="") {
        int64_t i=gguf_find_key(g,key.c_str());
        if (i<0) return fallback;
        if (gguf_get_kv_type(g,i)!=GGUF_TYPE_STRING) throw std::invalid_argument("invalid_gguf_type:"+key);
        return std::string(gguf_get_val_str(g,i));
    };
    auto u32=[g](const std::string & key, uint32_t fallback=0u) -> uint32_t {
        int64_t i=gguf_find_key(g,key.c_str());
        if (i<0) return fallback;
        switch (gguf_get_kv_type(g,i)) {
            case GGUF_TYPE_UINT32:return gguf_get_val_u32(g,i);
            case GGUF_TYPE_UINT16:return gguf_get_val_u16(g,i);
            case GGUF_TYPE_UINT8:return gguf_get_val_u8(g,i);
            case GGUF_TYPE_ARRAY: {
                if (gguf_get_arr_type(g,i)!=GGUF_TYPE_UINT32 || !gguf_get_arr_n(g,i)) break;
                auto * values=static_cast<const uint32_t *>(gguf_get_arr_data(g,i));
                return *std::max_element(values,values+gguf_get_arr_n(g,i));
            }
            default:break;
        }
        throw std::invalid_argument("invalid_gguf_integer:"+key);
    };
    Model out;
    out.arch=get_string("general.architecture");
    if (out.arch.empty() || out.arch.size()>96 || llama_arch_from_string(out.arch)==LLM_ARCH_UNKNOWN)
        throw std::invalid_argument("unsupported_gguf_architecture");
    out.kind=get_string("general.type","model");
    if (out.kind!="model") throw std::invalid_argument("unsupported_gguf_kind");
    if (u32("split.count",1)>1) throw std::invalid_argument("selection_requires_single_gguf");
    const auto key=out.arch+".";
    out.flags=llama_nexus_arch_traits(llama_arch_from_string(out.arch));
    out.file_type=u32("general.file_type",UINT32_MAX);
    out.context=u32(key+"context_length");
    out.blocks=u32(key+"block_count");
    out.width=u32(key+"embedding_length");
    out.experts=u32(key+"expert_count");
    out.used=u32(key+"expert_used_count");
    if (out.used>out.experts) throw std::invalid_argument("invalid_expert_geometry");
    out.chat=gguf_find_key(g,"tokenizer.chat_template")>=0;
    const auto causal=gguf_find_key(g,(key+"attention.causal").c_str());
    if (causal>=0 && gguf_get_kv_type(g,causal)==GGUF_TYPE_BOOL) out.causal=gguf_get_val_bool(g,causal);
    const auto file_size=std::filesystem::file_size(std::filesystem::u8path(path));
    const auto offset=gguf_get_data_offset(g);
    if (!gguf_get_n_tensors(g)) throw std::invalid_argument("missing_gguf_weights");
    for (int64_t i=0;i<gguf_get_n_tensors(g);++i) {
        const auto dt=gguf_get_tensor_type(g,i);
        const auto size=gguf_get_tensor_size(g,i);
        const auto pos=gguf_get_tensor_offset(g,i);
        if (size>UINT64_MAX-out.bytes) throw std::invalid_argument("gguf_tensor_size_overflow");
        if (offset>file_size || pos>file_size-offset || size>file_size-offset-pos) out.complete=false;
        out.histogram[ggml_type_name(dt)]+=size;
        out.bytes+=size;
        out.quantized|=ggml_is_quantized(dt);
        if (dt==GGML_TYPE_F16) {
            const int64_t * ne=gguf_get_tensor_ne(g,i);
            if (ne[0]>=256 && ne[0]<=32768 && ! (ne[0]%64) &&
                ne[1]>=16 && ne[1]<=1048576 && ne[2]==1 && ne[3]==1) ++out.f16_matrices;
        }
        if (ggml_is_quantized(dt)) {
            const int64_t * ne=gguf_get_tensor_ne(g,i);
            const bool small=dt==GGML_TYPE_Q4_0 || dt==GGML_TYPE_Q5_0 || dt==GGML_TYPE_Q8_0;
            const bool k=dt==GGML_TYPE_Q4_K || dt==GGML_TYPE_Q5_K || dt==GGML_TYPE_Q6_K;
            if ((small||k) && ne[0]>=256 && ne[0]<=4096 && ne[0]%(small?32:256)==0 &&
                ne[1]>=16 && ne[1]<=262144 && ne[2]==1 && ne[3]==1) {
                ++out.matvec_candidates[ggml_type_name(dt)];
                out.row_counts.push_back(ne[1]);
            } else ++out.excluded_layouts;
        }
        if (std::string(gguf_get_tensor_name(g,i))=="output.weight") {
            out.head=size;
            out.output=ggml_type_name(dt);
        }
    }
    uint64_t largest=0;
    for (const auto & x:out.histogram) if (x.second>largest) {
        largest=x.second; out.dominant=x.first;
    }
    return out;
}

struct Device {
    std::string name, backend;
    bool tiled=false, gpu=false;
    bool stripes=false;
    std::string isa="unknown";
    std::vector<std::string> features;
    int fp_rows=0, weight_mode=0;
};
inline std::vector<Device> devices() {
    // Do not call dev_memory here: Vulkan policy must be installed before
    // the logical device is materialized by any memory query.
    std::vector<Device> result;
    for (size_t i=0;i<ggml_backend_dev_count();++i) {
        const auto d=ggml_backend_dev_get(i);
        const auto reg=ggml_backend_dev_backend_reg(d);
        const auto type=ggml_backend_dev_type(d);
        if (type!=GGML_BACKEND_DEVICE_TYPE_CPU && type!=GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        Device found;
        found.name=ggml_backend_dev_name(d);
        found.backend=ggml_backend_reg_name(reg);
        found.tiled=ggml_backend_reg_get_proc_address(reg,"ggml_nexus_vk_head_v1")!=nullptr;
        found.gpu=type==GGML_BACKEND_DEVICE_TYPE_GPU;
        if (!found.gpu) {
            found.stripes=ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_stripes_v1")!=nullptr;
            const auto isa=reinterpret_cast<nx_cpu_kernel_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_kernel_v1"));
            if (isa) found.isa=isa();
            const auto fp=reinterpret_cast<nx_cpu_fp_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_fp_v1"));
            if (fp) found.fp_rows=std::max(0,int(fp(nullptr,-1)));
            const auto weight=reinterpret_cast<nx_cpu_weight_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_weight_only_v1"));
            if (weight) found.weight_mode=weight(nullptr,0,nullptr);
            const auto get=reinterpret_cast<ggml_backend_get_features_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_get_features"));
            if (get) for (auto * f=get(reg); f && f->name; ++f) found.features.emplace_back(f->name);
        }
        result.push_back(std::move(found));
    }
    return result;
}

enum class Plan { plain, transformer, local_gpt, routed, recurrent, qwen4 };
struct Rule {
    std::string name;
    std::vector<std::string> architectures;
    Plan plan=Plan::plain;
};
class Registry {
    std::vector<Rule> rules;
    std::set<std::string> ids, architectures;
public:
    // The first table is explicit. Fallback routes are separate so a new
    // architecture can be bound without accidentally shadowing a named rule.
    void add(Rule r) {
        if (r.name.empty() || r.architectures.empty() || ids.count(r.name) ||
            r.name=="auto" || r.name=="generic" || r.name=="manual" || r.name=="state" || r.name=="moe")
            throw std::invalid_argument("invalid_dispatch_rule");
        std::set<std::string> local;
        for (const auto & a:r.architectures)
            if (a.empty() || architectures.count(a) || !local.insert(a).second)
                throw std::invalid_argument("duplicate_dispatch_architecture");
        ids.insert(r.name);
        architectures.insert(local.begin(),local.end());
        rules.push_back(std::move(r));
    }
    static Registry standard() {
        Registry r;
        r.add({"qwen",{"qwen","qwen2","qwen2moe","qwen2vl","qwen3","qwen3moe","qwen3vl","qwen3vlmoe",
                        "qwen3next","qwen35","qwen35moe"},Plan::transformer});
        r.add({"qwen4",{"qwen4exp"},Plan::qwen4});
        r.add({"llama",{"llama","llama4","mistral3","mistral4","mistral-large4"},Plan::transformer});
        r.add({"gpt",{"gpt2","gptj","gptneox","gpt-oss"},Plan::local_gpt});
        r.add({"gemma",{"gemma","gemma2","gemma3","gemma3n","gemma4"},Plan::transformer});
        r.add({"phi",{"phi2","phi3","phimoe"},Plan::transformer});
        return r;
    }
    JSON list() const {
        JSON j=JSON::object();
        for (const auto & r:rules) j[r.name]=r.architectures;
        return {{"event","variants"},{"families",j},{"fallbacks",{"state","moe","generic"}},
            {"selectors",{"auto","manual"}},{"backend_architecture_count",llama_arch_all().size()}};
    }
    Rule choose(const Model & m,const std::string & requested) const {
        if (m.kind!="model" || !m.causal || (m.flags&NX_ARCH_DIFFUSION) || m.arch=="clip" ||
             m.arch.find("bert")!=std::string::npos || m.arch.find("embed")!=std::string::npos ||
             m.arch=="t5" || m.arch=="t5encoder" || m.arch=="paddleocr" || m.arch=="gemma4-assistant")
            throw std::invalid_argument("unsupported_noncausal_or_auxiliary_model");
        if (llama_arch_from_string(m.arch)==LLM_ARCH_UNKNOWN) throw std::invalid_argument("unsupported_gguf_architecture");
        if (requested=="generic") return {"generic",{},Plan::plain};
        Rule result=m.stateful()?Rule{"state",{},Plan::recurrent}:
                         m.experts?Rule{"moe",{},Plan::routed}:Rule{"generic",{},Plan::plain};
        for (const auto & r:rules)
            if (std::find(r.architectures.begin(),r.architectures.end(),m.arch)!=r.architectures.end()) {
                result=r;break;
            }
        if (requested!="auto" && requested!=result.name) throw std::invalid_argument("variant_mismatch:"+result.name);
        return result;
    }
};

inline JSON apply(Config & c,const Model & m,const std::vector<Device> & available,
                  const Registry & registry=Registry::standard()) {
    const auto rule=registry.choose(m,c.variant);
    JSON notes=JSON::array();
    Device selected;
    if (c.gpu_mib) {
        for (const auto & d:available) if (d.gpu && (c.device.empty()||d.name==c.device)) {
            if (selected.name.empty() || d.backend=="Vulkan") selected=d;
            if (d.backend=="Vulkan" || !c.device.empty()) break;
        }
        if (!selected.gpu) {
            if (!c.device.empty() || c.needs_vulkan() || c.expert_split || c.experts_mib || c.gpu_layers>=0)
                throw std::invalid_argument("requested_gpu_unavailable");
            c.gpu_mib=0;
            notes.push_back("no_discrete_gpu_using_cpu");
        } else c.device=selected.name;
    } else notes.push_back("no_gpu_budget_using_cpu");
    if (!c.gpu_mib) {
        for (const auto & d:available) if (!d.gpu) {selected=d;break;}
        if (selected.name.empty()) throw std::invalid_argument("missing_cpu_backend");
    }
    if (!m.complete && !c.diagnose) throw std::invalid_argument("truncated_gguf_weights");
    if (c.float_only && !m.plain_float()) throw std::invalid_argument("float_only_requires_native_f16_or_f32_weights");
    if (c.float_only && (selected.gpu || m.experts || m.stateful())) throw std::invalid_argument("float_only_requires_dense_cpu");
    if (c.float_only && (c.k_cache!="f32" || c.v_cache!="f32")) throw std::invalid_argument("float_only_requires_f32_kv");
    if (c.float_only) notes.push_back("float_weights_f32_dense_cpu_and_f32_kv");
    if (m.context && uint32_t(c.ctx)>m.context) {
        c.ctx=int(m.context);
        c.batch=std::min(c.batch,c.ctx);
        c.micro=std::min(c.micro,c.batch);
        notes.push_back("clamped_to_model_context");
    }
    if (c.draft>=c.micro) throw std::invalid_argument("window_exceeds_selected_context");
    if (c.expert_split && (m.arch!="qwen4exp" || !m.experts))
        throw std::invalid_argument("expert_split_requires_qwen4exp");
    if (m.stateful()) {
        notes.push_back("stateful_no_unsafe_kv_trim");
        if (c.draft && !(m.flags&NX_ARCH_ROLLBACK)) throw std::invalid_argument("no_state_rollback");
    }
    const bool vulkan=selected.backend=="Vulkan";
    const bool native_top1=!selected.gpu||vulkan;
    const bool optimized=rule.plan!=Plan::plain;
    if (c.top1 && !native_top1) throw std::invalid_argument("graph_top1_requires_cpu_or_vulkan");
    if (optimized && native_top1 && !c.stock_greedy) c.top1=true;
    if (optimized) c.persistent_pool=true;
    Device cpu;
    for (const auto & d:available) if (!d.gpu) { cpu=d; break; }
    if (m.bytes<32*MiB && !selected.gpu && !c.threads_explicit && optimized) {
        c.threads=std::min(2,c.threads);
        notes.push_back("small_cpu_model_reduce_barriers");
    }
    if (c.weight_only!="off") {
        const std::set<std::string> valid={"f32","f16","bf16","q4_0","q4_1","q5_0","q5_1","q8_0","q4_K","q5_K","q6_K"};
        for (const auto & t:m.histogram) if (!valid.count(t.first))
            throw std::invalid_argument("weight_only_unsupported_storage:"+t.first);
        if (selected.gpu || !cpu.weight_mode || c.k_cache!="f32" || c.v_cache!="f32" || c.repack)
            throw std::invalid_argument("weight_only_requires_cpu_f32_native_mapping");
        if (c.weight_only=="fused" && cpu.weight_mode<2) {
            c.weight_only="reference";
            notes.push_back("no_simd_use_weight_only_reference");
        }
        if (c.residual!="baseline" && c.weight_only!="fused") throw std::invalid_argument("residual_requires_fused_kernel");
        if (c.residual!="baseline") notes.push_back("experimental_approximate_split_swiglu");
        notes.push_back("original_weight_codes_float32_activation_float32_kv");
        notes.push_back("no_legacy_quantized_activation_fallback");
        if (m.stateful()) notes.push_back("recurrent_backend_state_distinct_from_attention_kv");
    }
    const bool can_fuse=!selected.gpu && cpu.fp_rows>0 && m.f16_matrices && m.plain_float();
    if (c.fp_lane=="auto") c.fp_lane=optimized && can_fuse ? "prefetch" : "stock";
    if (c.fp_lane!="stock") {
        if (!can_fuse) throw std::invalid_argument("float_lane_requires_supported_cpu_f16");
        c.persistent_pool=true;
        notes.push_back("single_vector_fp16_f32_shared_activations");
    }
    const auto candidate_count=m.candidates(c.threads);
    const bool known_isa=cpu.isa=="x86-avx512-vnni" || cpu.isa=="x86-avx2";
    // Tests on mixed Q5_0 / Q8_0 and multi-threaded K checkpoints
    // exposed load imbalance with static bands. Keep dynamic chunks there.
    if (c.cpu_stripes=="auto") {
        const bool small_blocks=m.histogram.count("q4_0")||m.histogram.count("q5_0")||m.histogram.count("q8_0");
        const bool enable=!selected.gpu && optimized && candidate_count && cpu.stripes &&
                          known_isa && !small_blocks && c.threads==1;
        c.cpu_stripes=enable ? "on" : "off";
        if (!selected.gpu && candidate_count && !enable && known_isa)
            notes.push_back("dynamic_chunks_for_mixed_or_multithreaded_decode");
    }
    if ((c.cpu_stripes=="on" || c.cpu_stripes=="adaptive") && !cpu.stripes) throw std::invalid_argument("cpu_stripes_not_available");
    if (c.cpu_stripes=="adaptive" && (!candidate_count || selected.gpu || c.draft))
        throw std::invalid_argument("adaptive_transport_requires_supported_cpu_matvec");
    if (c.cpu_stripes=="adaptive") notes.push_back("feedback_controlled_cpu_row_transport");
    if (c.cpu_stripes=="on") notes.push_back("worker_private_quantized_matvec");
    if (!selected.gpu && c.weight_only=="off") {
        if (!candidate_count && !can_fuse) notes.push_back("shape_or_quant_not_eligible_use_backend_matvec");
        if (m.excluded_layouts) notes.push_back("other_quantized_shapes_use_backend");
        if (!known_isa || !cpu.stripes) notes.push_back("no_optimized_cpu_profile_using_backend");
        else if (cpu.isa=="x86-avx2") notes.push_back("no_vnni_use_avx2_scale_unpack_and_regular_row_dots");
    }
    if (!optimized) notes.push_back("generic_backend_compatibility_not_certified");
    if (c.gpu_layers<0 && m.quantized && vulkan && optimized && selected.tiled &&
         (m.output=="q8_0" || m.output=="q5_K" || m.output=="q6_K")) {
        c.vk_tile_head=true;
        notes.push_back("limit_vocabulary_probe_to_output_rows");
    }
    if (rule.plan==Plan::qwen4 && selected.gpu && m.experts && c.gpu_layers<0) {
        c.expert_split=true;
        c.repack=false;
        notes.push_back("prefer_dense_trunk_before_routed_packs");
    }
    if (c.expert_window_mib && (!m.experts || !m.used || m.experts>4096 || c.weight_only=="off" ||
            selected.gpu || c.map_policy=="legacy"))
        throw std::invalid_argument("expert_window_requires_strict_cpu_moe");
    if (c.decode_policy!="legacy" && (c.decode_policy!="bands" || c.weight_only!="fused" || selected.gpu))
        throw std::invalid_argument("bands_requires_strict_fused_cpu");
    if (c.dense_policy!="legacy" && (c.dense_policy!="anchor" || !c.dense_window_mib))
        throw std::invalid_argument("invalid_dense_policy_or_missing_window");
    if (c.dense_window_mib && (c.weight_only=="off" || selected.gpu || c.map_policy=="legacy"))
        throw std::invalid_argument("dense_window_requires_strict_cpu");
    if (c.map_policy=="auto") {
        const bool demand=(c.weight_only!="off" && (c.dense_window_mib || c.expert_window_mib || m.arch=="qwen4exp" ||
            (m.experts && m.bytes>=4096*MiB) || (c.working_mib && m.bytes>c.working_mib*MiB))) ||
            (m.experts && m.bytes>=8192*MiB) || (c.ram_cap_mib && m.bytes>uint64_t(c.ram_cap_mib)*MiB);
        c.map_policy=demand?"demand":"legacy";
    }
    if (c.map_policy=="demand") notes.push_back("skip_whole_mapping_prefetch");
    if (c.dense_window_mib) notes.push_back("bound_encoded_dense_views_not_os_cache");
    if (c.dense_policy=="anchor") notes.push_back("soft_retain_dominant_dense_view");
    if (c.expert_window_mib) notes.push_back("bound_selected_expert_views_not_os_cache");
    if (m.experts) notes.push_back("routed_model_keep_expert_cache_explicit");
    if (rule.plan==Plan::local_gpt && !m.chat) notes.push_back("raw_prompt_no_chat_template");
    if (m.stateful() && !c.draft) notes.push_back("no_speculative_state_slots");
    if (!m.complete) notes.push_back("metadata_only_incomplete_payload");
    return {{"requested",c.variant},{"variant",rule.name},{"architecture",m.arch},
        {"residual_mode",c.residual},{"dense_window_mib",c.dense_window_mib},{"dense_policy",c.dense_policy},{"decode_policy",c.decode_policy},{"map_policy",c.map_policy},{"expert_window_mib",c.expert_window_mib},
        {"weight_only",c.weight_only},{"activation_policy",c.weight_only!="off"?"f32_weight_dot":"backend_default"},
        {"k_cache",c.k_cache},{"v_cache",c.v_cache},{"float_only",c.float_only},{"fp_lane",c.fp_lane},{"fp_rows_per_tile",cpu.fp_rows},
        {"cpu_kernel_build",cpu.isa},{"cpu_features",cpu.features},{"eligible_matvec_tensors",candidate_count},{"backend",selected.backend},{"device",selected.name},{"gpu_mib",c.gpu_mib},
        {"vulkan_tiling",c.vk_tile_head},{"expert_split",c.expert_split},{"repack",c.repack},
        {"graph_top1",c.top1},{"pool_requested",c.persistent_pool},{"cpu_stripes",c.cpu_stripes},{"prefill_policy",c.prefill_policy},{"context",c.ctx},{"batch",c.batch},{"ubatch",c.micro},
        {"threads",c.threads},{"threads_batch",c.thread_batch},{"stateful",m.stateful()},
        {"reasons",notes},{"metadata",m.describe()}};
}
} // namespace nx::dispatch

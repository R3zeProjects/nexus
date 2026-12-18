#include "nexus_next/execution.hpp"
#include <algorithm>
#include <limits>
#include <utility>

namespace nexus::next::v1 {
namespace {
using C = ProfileCode;
using Check = std::expected<void,ProfileFailure>;
using enum WeightMode;

[[nodiscard]] auto denied(C code, std::string detail={}) {
    return std::unexpected(ProfileFailure{code,std::move(detail)});
}

[[nodiscard]] bool valid_modes(const ExecutionRequest& req) {
    const auto& p = req.precision;
    const auto& w = req.windows;
    return !mode_name(p.weights).empty() && !mode_name(p.kv.k).empty() && !mode_name(p.kv.v).empty()
        && !mode_name(p.residual).empty() && !mode_name(req.cpu.lane).empty() && !mode_name(req.cpu.stripes).empty()
        && !mode_name(w.mapping).empty() && !mode_name(w.dense).empty() && !mode_name(w.decode).empty();
}
[[nodiscard]] Check check_request(const ExecutionRequest& req, const ExecutionModel& m) {
    if (!valid_modes(req) || m.family.plan > RoutePlan::qwen4) return denied(C::invalid_profile);
    if (req.cpu.threads < 1 || req.cpu.threads > 512) return denied(C::invalid_threads);
    const auto caps = req.windows.caps;
    constexpr Count ceiling=1048576;
    if (caps.dense.count()>ceiling || caps.expert.count()>ceiling || caps.working.count()>ceiling)
        return denied(C::invalid_windows);
    if (!check_experts(m.data.experts)) return denied(C::invalid_experts);
    if (req.generation.stock && req.generation.graph) return denied(C::incompatible_samplers);
    if (!check_payload(m.data.complete,req.generation.diagnose)) return denied(C::truncated);
    return {};
}
[[nodiscard]] bool plain(const ExecutionModel& m) {
    return !m.histogram.empty() && std::ranges::all_of(m.histogram,[](const auto& entry) {
        return entry.first=="f16" || entry.first=="f32";
    });
}
[[nodiscard]] bool f32_kv(const Precision& p) {
    return p.kv == CachePair{CacheType::f32,CacheType::f32};
}
[[nodiscard]] Check preflight(ExecutionPlan& out, const ExecutionModel& m, ExecutionDevice device) {
    auto& q = out.effective;
    auto& g = q.generation;
    const auto& p = q.precision;
    if (p.float_only) {
        if (!plain(m)) return denied(C::float_storage);
        if (device.gpu || m.data.experts.available || m.family.stateful) return denied(C::float_dense);
        if (!f32_kv(p)) return denied(C::float_kv);
        out.notes.add("float_weights_f32_dense_cpu_and_f32_kv");
    }
    if (p.weights==off && ((p.kv.k==CacheType::f32)!=(p.kv.v==CacheType::f32))) return denied(C::unpaired_f32);
    const auto frame = shape(g.frame,m.data.context);
    if (!frame) return denied(frame.error()==ManifestError::window_exceeds_selected_context
                              ? C::invalid_draft : C::invalid_frame);
    if (frame->context != g.frame.context) out.notes.add("clamped_to_model_context");
    g.frame = *frame;
    if (q.gpu.split && (!m.family.qwen4exp || !m.data.experts.available)) return denied(C::split);
    if (m.family.stateful) {
        out.notes.add("stateful_no_unsafe_kv_trim");
        if (g.frame.draft && !m.family.rollback) return denied(C::no_rollback);
    }
    if ((q.gpu.needs_vulkan || q.gpu.tile) && (!device.gpu || !device.vulkan)) return denied(C::vk_unavailable);
    if (q.gpu.tile && !device.tiled) return denied(C::vk_head);
    const bool native_graph = !device.gpu || device.vulkan;
    if (g.graph && !native_graph) return denied(C::top1);
    if (m.family.plan != RoutePlan::plain) {
        if (native_graph && !g.stock) g.graph = true;
        q.cpu.pool = true;
        if (!device.gpu && !q.cpu.explicit_threads && m.data.bytes.count()<32*units_per_mib) {
            q.cpu.threads = std::min(q.cpu.threads,2);
            out.notes.add("small_cpu_model_reduce_barriers");
        }
    }
    return {};
}
[[nodiscard]] Check weights(ExecutionPlan& out, const ExecutionModel& m, ExecutionDevice device) {
    auto& q = out.effective;
    auto& p = q.precision;
    if (p.weights==off) {
        if (p.residual!=Residual::baseline) return denied(C::residual);
        return {};
    }
    constexpr std::array<std::string_view,11> accepted{
        "f32","f16","bf16","q4_0","q4_1","q5_0","q5_1","q8_0","q4_K","q5_K","q6_K"};
    for (const auto& [label,bytes] : m.histogram) {
        if (std::ranges::find(accepted,label)==accepted.end()) return denied(C::weight_storage,label);
    }
    if (device.gpu || device.cpu.weight_mode<=0 || !f32_kv(p) || p.repack || p.float_only ||
        q.gpu.explicit_layers || q.generation.frame.draft || q.cpu.lane != FpLane::automatic ||
        q.cpu.stripes==Stripes::on || q.cpu.stripes==Stripes::adaptive)
        return denied(C::weight_native);
    if (p.weights==fused && device.cpu.weight_mode<2) {
        p.weights=reference;
        out.notes.add("no_simd_use_weight_only_reference");
    }
    if (p.residual!=Residual::baseline) {
        if (p.weights!=fused) return denied(C::residual);
        out.notes.add("experimental_approximate_split_swiglu");
    }
    out.notes.add("original_weight_codes_float32_activation_float32_kv");
    out.notes.add("no_legacy_quantized_activation_fallback");
    if (m.family.stateful) out.notes.add("recurrent_backend_state_distinct_from_attention_kv");
    return {};
}
[[nodiscard]] Check compute(ExecutionPlan& out, const ExecutionModel& m, ExecutionDevice device, RowCount count) {
    auto& cpu = out.effective.cpu;
    const auto& hw = device.cpu;
    const bool can_fuse = !device.gpu && hw.fp_rows>0 && m.layout.f16 && plain(m);
    const bool optimized = m.family.plan != RoutePlan::plain;
    if (cpu.lane==FpLane::automatic) cpu.lane = optimized && can_fuse ? FpLane::prefetch : FpLane::stock;
    if (cpu.lane!=FpLane::stock) {
        if (!can_fuse) return denied(C::float_lane);
        cpu.pool=true;
        out.notes.add("single_vector_fp16_f32_shared_activations");
    }
    out.candidates=count(m.rows,cpu.threads);
    const bool known = hw.isa=="x86-avx512-vnni" || hw.isa=="x86-avx2";
    if (cpu.stripes==Stripes::automatic) {
        const bool small = m.histogram.contains("q4_0") || m.histogram.contains("q5_0") ||
                           m.histogram.contains("q8_0");
        const bool enable = !device.gpu && optimized && out.candidates && hw.stripes && known &&
                            !small && cpu.threads==1;
        cpu.stripes=enable ? Stripes::on : Stripes::off;
        if (!device.gpu && out.candidates && !enable && known)
            out.notes.add("dynamic_chunks_for_mixed_or_multithreaded_decode");
    }
    if (cpu.stripes!=Stripes::off && !hw.stripes) return denied(C::no_stripes);
    if (cpu.stripes==Stripes::adaptive) {
        if (!out.candidates || device.gpu || out.effective.generation.frame.draft) return denied(C::adaptive);
        out.notes.add("feedback_controlled_cpu_row_transport");
    }
    if (cpu.stripes==Stripes::on) out.notes.add("worker_private_quantized_matvec");
    if (!device.gpu && out.effective.precision.weights==off) {
        if (!out.candidates && !can_fuse) out.notes.add("shape_or_quant_not_eligible_use_backend_matvec");
        if (m.layout.excluded) out.notes.add("other_quantized_shapes_use_backend");
        if (!known || !hw.stripes) out.notes.add("no_optimized_cpu_profile_using_backend");
        else if (hw.isa=="x86-avx2") out.notes.add("no_vnni_use_avx2_scale_unpack_and_regular_row_dots");
    }
    if (!optimized) out.notes.add("generic_backend_compatibility_not_certified");
    return {};
}

void gpu_hints(ExecutionPlan& out, const ExecutionModel& m, ExecutionDevice device) {
    auto& gpu = out.effective.gpu;
    if (!device.gpu || gpu.explicit_layers) return;
    const auto storage=m.layout.output;
    if (device.vulkan && device.tiled && m.data.quantized && m.family.plan!=RoutePlan::plain &&
        (storage=="q8_0" || storage=="q5_K" || storage=="q6_K")) {
        gpu.tile=true;
        out.notes.add("limit_vocabulary_probe_to_output_rows");
    }
    if (m.family.plan==RoutePlan::qwen4 && m.data.experts.available) {
        gpu.split=true;
        out.effective.precision.repack=false;
        out.notes.add("prefer_dense_trunk_before_routed_packs");
    }
}
[[nodiscard]] Check mapping(ExecutionPlan& out, const ExecutionModel& m, ExecutionDevice device) {
    auto& w = out.effective.windows;
    const auto type=out.effective.precision.weights;
    const bool strict = type!=off && !device.gpu;
    const auto [available,active]=m.data.experts;
    const auto [dense,expert,working]=w.caps;
    if (expert.count()) {
        if (!available || !active || available>4096 || !strict || w.mapping==MapPolicy::legacy)
            return denied(C::expert_window);
        if (working.count() && expert>=working) return denied(C::expert_reserve);
    }
    if (w.decode==DecodePolicy::bands && (type!=fused || device.gpu)) return denied(C::bands);
    if (w.dense==DensePolicy::anchor && !dense.count()) return denied(C::anchor);
    if (dense.count()) {
        if (!strict || w.mapping==MapPolicy::legacy) return denied(C::dense_window);
        // Проверка выше гарантирует expert < working при ненулевом working.
        if (working.count() && dense.count()>=working.count()-expert.count()) return denied(C::dense_reserve);
    }
    if (w.mapping==MapPolicy::automatic) {
        const auto limit=to_bytes(working);
        if (!limit) return denied(C::invalid_windows);
        const bool demand=strict && (dense.count() || expert.count() || m.family.qwen4exp ||
            (available && m.data.bytes.count()>=4096*units_per_mib) || (working.count() && m.data.bytes>*limit));
        w.mapping=demand ? MapPolicy::demand : MapPolicy::legacy;
    }
    if (w.mapping==MapPolicy::demand) out.notes.add("skip_whole_mapping_prefetch");
    if (dense.count()) out.notes.add("bound_encoded_dense_views_not_os_cache");
    if (w.dense==DensePolicy::anchor) out.notes.add("soft_retain_dominant_dense_view");
    if (expert.count()) out.notes.add("bound_selected_expert_views_not_os_cache");
    if (available) out.notes.add("routed_model_keep_expert_cache_explicit");
    if (m.family.plan==RoutePlan::local_gpt && !m.family.chat) out.notes.add("raw_prompt_no_chat_template");
    if (m.family.stateful && !out.effective.generation.frame.draft) out.notes.add("no_speculative_state_slots");
    if (!m.data.complete) out.notes.add("metadata_only_incomplete_payload");
    return {};
}
} // namespace

std::string_view reason(ProfileCode code) noexcept {
    switch (code) {
    case C::invalid_profile: return "invalid_execution_profile";
    case C::invalid_threads: return "invalid_threads";
    case C::invalid_windows: return "out_of_range";
    case C::invalid_experts: return "invalid_expert_geometry";
    case C::invalid_frame: return "invalid_batch_geometry";
    case C::invalid_draft: return "window_exceeds_selected_context";
    case C::incompatible_samplers: return "incompatible_samplers";
    case C::unpaired_f32: return "use_paired_f32_kv";
    case C::truncated: return "truncated_gguf_weights";
    case C::float_storage: return "float_only_requires_native_f16_or_f32_weights";
    case C::float_dense: return "float_only_requires_dense_cpu";
    case C::float_kv: return "float_only_requires_f32_kv";
    case C::split: return "expert_split_requires_qwen4exp";
    case C::no_rollback: return "no_state_rollback";
    case C::top1: return "graph_top1_requires_cpu_or_vulkan";
    case C::vk_unavailable: return "vulkan_policy_unavailable";
    case C::vk_head: return "vulkan_head_policy_unavailable";
    case C::weight_storage: return "weight_only_unsupported_storage:";
    case C::weight_native: return "weight_only_requires_cpu_f32_native_mapping";
    case C::residual: return "residual_requires_fused_kernel";
    case C::float_lane: return "float_lane_requires_supported_cpu_f16";
    case C::no_stripes: return "cpu_stripes_not_available";
    case C::adaptive: return "adaptive_transport_requires_supported_cpu_matvec";
    case C::expert_window: return "expert_window_requires_strict_cpu_moe";
    case C::bands: return "bands_requires_strict_fused_cpu";
    case C::anchor: return "invalid_dense_policy_or_missing_window";
    case C::dense_window: return "dense_window_requires_strict_cpu";
    case C::expert_reserve: return "expert_window_requires_strict_demand_and_headroom";
    case C::dense_reserve: return "dense_window_requires_strict_demand_and_headroom";
    case C::reason_limit: return "execution_reason_limit";
    }
    return "unknown_profile_error";
}
namespace detail {
ExecutionResult resolve_execution(ExecutionRequest request, const ExecutionModel& m,
                                  ExecutionDevice device, RowCount count) {
    if (auto ok=check_request(request,m); !ok) return std::unexpected(std::move(ok.error()));
    ExecutionPlan out{request};
    if (auto ok=preflight(out,m,device); !ok) return std::unexpected(std::move(ok.error()));
    if (auto ok=weights(out,m,device); !ok) return std::unexpected(std::move(ok.error()));
    if (auto ok=compute(out,m,device,count); !ok) return std::unexpected(std::move(ok.error()));
    gpu_hints(out,m,device);
    if (auto ok=mapping(out,m,device); !ok) return std::unexpected(std::move(ok.error()));
    if (out.notes.overflowed()) return denied(C::reason_limit);
    return out;
}
} // namespace detail
} // namespace nexus::next::v1

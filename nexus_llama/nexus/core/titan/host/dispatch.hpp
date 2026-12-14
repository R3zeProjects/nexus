#pragma once
#include "limits.hpp"
#include "llama-ext.h"
#include <gguf.h>
#include "manifest_bridge.hpp"
#include "execution_bridge.hpp"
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
        return ::nexus::next::bridge::Rows::count(row_counts,threads);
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
    return ::nexus::next::bridge::inspect_model<Model>(path);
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

using Plan = ::nexus::next::v1::RoutePlan;
using Rule = ::nexus::next::v1::FamilyRule;
using Registry = ::nexus::next::bridge::RegistryAdapter<::nexus::next::bridge::FamilyCatalog, Model>;

inline JSON apply(Config & c,const Model & m,const std::vector<Device> & available,
                  const Registry & registry=Registry::standard()) {
    return ::nexus::next::bridge::execute(c,m,available,registry);
}
} // namespace nx::dispatch

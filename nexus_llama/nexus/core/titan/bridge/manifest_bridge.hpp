#pragma once
#include "nexus_next/manifest.hpp"
#include "nexus_next/model_source.hpp"
#include "worker_bridge.hpp"
#include <gguf.h>
#include "llama-ext.h"
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

// Одна граница между внешним GGUF API и версионированными типами Nexus Next.
namespace nexus::next::bridge {
[[noreturn]] inline void manifest_error(contract::ManifestError error, const std::string& key = {}) {
    using E = contract::ManifestError;
    switch (error) {
    case E::unsupported_gguf_architecture: throw std::invalid_argument("unsupported_gguf_architecture");
    case E::unsupported_gguf_kind: throw std::invalid_argument("unsupported_gguf_kind");
    case E::selection_requires_single_gguf: throw std::invalid_argument("selection_requires_single_gguf");
    case E::invalid_expert_geometry: throw std::invalid_argument("invalid_expert_geometry");
    case E::invalid_gguf_integer: throw std::invalid_argument("invalid_gguf_integer:"+key);
    case E::missing_gguf_weights: throw std::invalid_argument("missing_gguf_weights");
    case E::gguf_tensor_size_overflow: throw std::invalid_argument("gguf_tensor_size_overflow");
    case E::truncated_gguf_weights: throw std::invalid_argument("truncated_gguf_weights");
    case E::invalid_batch_geometry: throw std::invalid_argument("invalid_batch_geometry");
    case E::window_exceeds_selected_context: throw std::invalid_argument("window_exceeds_selected_context");
    }
    throw std::logic_error("unknown_manifest_error");
}
inline void ensure(contract::ManifestResult<void> check) {
    if (!check) manifest_error(check.error());
}

[[nodiscard]] inline contract::Storage storage(ggml_type type) noexcept {
    using S = contract::Storage;
    switch (type) {
    case GGML_TYPE_F16: return S::f16;
    case GGML_TYPE_Q4_0: case GGML_TYPE_Q5_0: case GGML_TYPE_Q8_0: return S::small;
    case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: return S::k_block;
    default: return ggml_is_quantized(type) ? S::other_quantized : S::ordinary;
    }
}

class GgufReader final {
    using Owner = std::unique_ptr<gguf_context,decltype(&gguf_free)>;
    Owner file_;
    contract::Count count_{};
public:
    static constexpr int version = 1;
    explicit GgufReader(std::FILE* source)
        : file_(gguf_init_from_file_ptr(source,{true,nullptr}),gguf_free) {
        if (!file_) throw std::invalid_argument("invalid_gguf");
        const auto n = gguf_get_n_tensors(file_.get());
        if (n < 0) throw std::invalid_argument("invalid_gguf");
        count_ = static_cast<contract::Count>(n);
    }
    [[nodiscard]] contract::Count size() const noexcept { return count_; }
    [[nodiscard]] contract::Bytes offset() const noexcept {
        return contract::Bytes{static_cast<contract::Count>(gguf_get_data_offset(file_.get()))};
    }
    [[nodiscard]] contract::Tensor at(contract::Count index) const {
        if (index >= count_) throw std::out_of_range("invalid_tensor_index");
        const auto* file = file_.get();
        const auto i = static_cast<std::int64_t>(index);
        const auto type = gguf_get_tensor_type(file,i);
        const auto* dim = gguf_get_tensor_ne(file,i);
        static_assert(GGML_MAX_DIMS == 4);
        const contract::Layout layout{ggml_type_name(type),storage(type),{dim[0],dim[1],dim[2],dim[3]}};
        const contract::Bytes start{static_cast<contract::Count>(gguf_get_tensor_offset(file,i))};
        const contract::Bytes length{static_cast<contract::Count>(gguf_get_tensor_size(file,i))};
        const std::string_view label{gguf_get_tensor_name(file,i)};
        return {layout,start,length,label=="output.weight"};
    }
    [[nodiscard]] std::int64_t find(const std::string& key) const {
        return gguf_find_key(file_.get(),key.c_str());
    }
    [[nodiscard]] bool causal(const std::string& key) const {
        const auto index = find(key);
        return index < 0 || gguf_get_kv_type(file_.get(),index) != GGUF_TYPE_BOOL
            || gguf_get_val_bool(file_.get(),index);
    }
    [[nodiscard]] std::string text(const std::string& key, const char* fallback="") const {
        const auto index = find(key);
        if (index < 0) return fallback;
        if (gguf_get_kv_type(file_.get(),index) != GGUF_TYPE_STRING)
            throw std::invalid_argument("invalid_gguf_type:"+key);
        return gguf_get_val_str(file_.get(),index);
    }
    [[nodiscard]] std::uint32_t integer(const std::string& key, std::uint32_t fallback=0) const {
        const auto index = find(key);
        if (index < 0) return fallback;
        const auto* file = file_.get();
        switch (gguf_get_kv_type(file,index)) {
        case GGUF_TYPE_UINT8: return gguf_get_val_u8(file,index);
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(file,index);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(file,index);
        case GGUF_TYPE_ARRAY: {
            if (gguf_get_arr_type(file,index) != GGUF_TYPE_UINT32) break;
            const auto count = gguf_get_arr_n(file,index);
            constexpr auto word = sizeof(std::uint32_t);
            if (!count || count > std::numeric_limits<std::size_t>::max()/word) break;
            const auto* start = static_cast<const std::byte*>(gguf_get_arr_data(file,index));
            if (!start) break;
            const auto parsed = contract::array_max({start,count*word});
            if (parsed) return *parsed;
            break;
        }
        default: break;
        }
        manifest_error(contract::ManifestError::invalid_gguf_integer,key);
    }
};
static_assert(contract::TensorSourceV1<GgufReader>);

[[noreturn]] inline void load_failure(contract::LoadError error) {
    throw std::runtime_error(std::string{contract::load_reason(error)});
}
[[nodiscard]] inline contract::ModelSource open_model(std::string_view path) {
    auto file=contract::ModelSource::open(path);
    if (!file) load_failure(file.error());
    return std::move(*file);
}
/// Мост владеет всеми преобразованиями обратно в прежнюю структуру отчёта.
template<class LegacyModel>
[[nodiscard]] LegacyModel inspect_model(contract::ModelSource& source) {
    if (const auto ok=source.restart(); !ok) load_failure(ok.error());
    const GgufReader reader{source.borrow()};
    LegacyModel model;
    model.arch = reader.text("general.architecture");
    const auto family = llama_arch_from_string(model.arch);
    contract::Identity identity{model.arch,"model",family != LLM_ARCH_UNKNOWN,1};
    ensure(contract::check_identity(identity));
    model.kind = reader.text("general.type","model");
    identity.kind = model.kind;
    ensure(contract::check_identity(identity));
    identity.parts = reader.integer("split.count",1);
    ensure(contract::check_identity(identity));

    model.flags = llama_nexus_arch_traits(family);
    model.file_type = reader.integer("general.file_type",UINT32_MAX);
    const auto prefix = model.arch+".";
    model.context = reader.integer(prefix+"context_length");
    model.blocks = reader.integer(prefix+"block_count");
    model.width = reader.integer(prefix+"embedding_length");
    model.experts = reader.integer(prefix+"expert_count");
    model.used = reader.integer(prefix+"expert_used_count");
    ensure(contract::check_experts({model.experts,model.used}));
    model.chat = reader.find("tokenizer.chat_template") >= 0;
    model.causal = reader.causal(prefix+"attention.causal");

    const contract::Payload file{source.size(),reader.offset()};
    auto report = contract::inspect_weights<Kernel>(file,reader);
    if (!report) manifest_error(report.error());
    model.complete = report->complete;
    auto& w = report->weights;
    model.dominant = std::move(w.dominant);
    model.output = std::move(w.output);
    model.head = w.head.count();
    model.bytes = w.total.count();
    model.histogram = std::move(w.histogram);
    auto& s = report->shapes;
    model.quantized = s.quantized;
    model.f16_matrices = s.f16;
    model.matvec_candidates = std::move(s.candidates);
    model.row_counts = std::move(s.rows);
    model.excluded_layouts = s.excluded;
    if (const auto ok=source.check(); !ok) load_failure(ok.error());
    return model;
}

template<class LegacyModel>
[[nodiscard]] LegacyModel inspect_model(const std::string& path) {
    auto source=open_model(path);
    return inspect_model<LegacyModel>(source);
}

[[nodiscard]] inline contract::Geometry resolve_shape(contract::Geometry request, std::uint32_t limit) {
    const auto resolved = contract::shape(request,limit);
    if (!resolved) manifest_error(resolved.error());
    return *resolved;
}
} // namespace nexus::next::bridge

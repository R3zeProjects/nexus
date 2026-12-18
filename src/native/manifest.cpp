#include "nexus_next/manifest.hpp"
#include <algorithm>
#include <cstring>

namespace nexus::next::v1 {
namespace {
using E = ManifestError;
}
ManifestResult<void> check_identity(Identity input) noexcept {
    if (!input.recognized || input.architecture.empty() || input.architecture.size() > 96)
        return std::unexpected(E::unsupported_gguf_architecture);
    if (input.kind != "model") return std::unexpected(E::unsupported_gguf_kind);
    if (input.parts > 1) return std::unexpected(E::selection_requires_single_gguf);
    return {};
}
ManifestResult<void> check_experts(ExpertPair pair) noexcept {
    if (pair.active > pair.available) return std::unexpected(E::invalid_expert_geometry);
    return {};
}
ManifestResult<std::uint32_t> array_max(std::span<const std::byte> bytes) noexcept {
    using Word = std::uint32_t;
    if (bytes.empty() || bytes.size() % sizeof(Word)) return std::unexpected(E::invalid_gguf_integer);
    Word maximum{};
    while (!bytes.empty()) {
        Word element{};
        std::memcpy(&element,bytes.data(),sizeof(Word));
        maximum = std::max(maximum,element);
        bytes = bytes.subspan(sizeof(Word));
    }
    return maximum;
}
ManifestResult<Geometry> shape(Geometry v, std::uint32_t model_context) noexcept {
    if (v.context < 64 || v.context > 1048576 || v.batch < 1 || v.batch > v.context ||
        v.batch > 65536 || v.micro < 1 || v.micro > v.batch || v.draft < 0 || v.draft > 31)
        return std::unexpected(E::invalid_batch_geometry);
    if (model_context && model_context < static_cast<std::uint32_t>(v.context)) {
        v.context = static_cast<int>(model_context);
        v.batch = std::min(v.batch,v.context);
        v.micro = std::min(v.micro,v.batch);
    }
    if (v.draft >= v.micro) return std::unexpected(E::window_exceeds_selected_context);
    return v;
}
ManifestResult<void> check_payload(bool complete, bool diagnose) noexcept {
    if (!complete && !diagnose) return std::unexpected(E::truncated_gguf_weights);
    return {};
}

namespace detail {
bool covers(Payload p, const Tensor& tensor) noexcept {
    if (p.data_offset > p.file) return false;
    const auto body = p.file.count() - p.data_offset.count();
    return tensor.offset.count() <= body && tensor.size.count() <= body - tensor.offset.count();
}

void classify(Manifest& out, const Tensor& tensor) {
    const auto& layout = tensor.layout;
    const auto& [columns,rows,planes,blocks] = layout.extent;
    const bool matrix = planes == 1 && blocks == 1 && rows >= 16 && columns >= 256;
    auto& shapes = out.shapes;
    // Размер одного типа не превосходит общей суммы после проверки переполнения.
    const std::string name{layout.name};
    out.weights.histogram[name] += tensor.size.count();
    if (tensor.output) {
        out.weights.output = name;
        out.weights.head = tensor.size;
    }
    if (layout.storage == Storage::ordinary) return;
    if (layout.storage == Storage::f16) {
        if (matrix && columns <= 32768 && columns%64 == 0 && rows <= 1048576) ++shapes.f16;
        return;
    }
    shapes.quantized = true;
    const bool small = layout.storage == Storage::small;
    const bool allowed = small || layout.storage == Storage::k_block;
    const Signed step = small ? 32 : 256;
    if (matrix && allowed && columns <= 4096 && columns%step == 0 && rows <= 262144) {
        ++shapes.candidates[name];
        shapes.rows.push_back(rows);
    } else {
        ++shapes.excluded;
    }
}

void dominant(WeightStats& out) {
    Count largest{};
    for (const auto& [name,bytes] : out.histogram) {
        if (bytes > largest) {
            largest = bytes;
            out.dominant = name;
        }
    }
}
} // namespace detail
} // namespace nexus::next::v1

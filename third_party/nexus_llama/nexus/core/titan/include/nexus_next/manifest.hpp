#pragma once
#include "nexus_next/budget.hpp"
#include <array>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace nexus::next::v1 {
enum class ManifestError : std::uint8_t {
    unsupported_gguf_architecture, unsupported_gguf_kind, selection_requires_single_gguf,
    invalid_expert_geometry, invalid_gguf_integer, missing_gguf_weights, gguf_tensor_size_overflow,
    truncated_gguf_weights, invalid_batch_geometry, window_exceeds_selected_context
};
template<class T> using ManifestResult = std::expected<T, ManifestError>;

struct Identity final {
    std::string_view architecture, kind;
    bool recognized;
    std::uint32_t parts;
};
struct ExpertPair final { std::uint32_t available, active; };
struct Geometry final {
    int context, batch, micro, draft;
    constexpr bool operator==(const Geometry&) const noexcept = default;
};
struct Payload final { Bytes file, data_offset; };
enum class Storage : std::uint8_t { ordinary, f16, small, k_block, other_quantized };

struct Layout final {
    std::string_view name;
    Storage storage;
    std::array<Signed,4> extent;
};
struct Tensor final {
    Layout layout;
    Bytes offset, size;
    bool output;
};
struct WeightStats final {
    std::map<std::string,Count> histogram;
    std::string dominant, output;
    Bytes head{};
    Bytes total{};
};
struct ShapeStats final {
    Count f16{}, excluded{};
    bool quantized{};
    std::map<std::string,Count> candidates;
    std::vector<Signed> rows;
};
struct Manifest final {
    WeightStats weights;
    ShapeStats shapes;
    bool complete = true;
};

/// Источник владеет дескрипторами. Имя Layout действительно до следующего чтения.
template<class T>
concept TensorSourceV1 = requires(const T& source, Count index) {
    requires T::version == 1;
    { source.size() } noexcept -> std::same_as<Count>;
    { source.at(index) } -> std::same_as<Tensor>;
};

[[nodiscard]] ManifestResult<void> check_identity(Identity) noexcept;
[[nodiscard]] ManifestResult<void> check_experts(ExpertPair) noexcept;
/// Элементы, уже декодированные библиотекой GGUF в порядке байтов хоста.
[[nodiscard]] ManifestResult<std::uint32_t> array_max(std::span<const std::byte>) noexcept;
[[nodiscard]] ManifestResult<Geometry> shape(Geometry requested, std::uint32_t model_context) noexcept;
[[nodiscard]] ManifestResult<void> check_payload(bool complete, bool diagnose) noexcept;

namespace detail {
[[nodiscard]] bool covers(Payload, const Tensor&) noexcept;
void classify(Manifest&, const Tensor&);
void dominant(WeightStats&);
} // namespace detail

/// Локальная сводка публикуется только целиком. Нет выделения по длине тензора.
template<AddV1 Kernel, TensorSourceV1 Reader>
[[nodiscard]] ManifestResult<Manifest> inspect_weights(Payload payload, const Reader& source) {
    const auto count = source.size();
    if (!count) return std::unexpected(ManifestError::missing_gguf_weights);
    Manifest pending;
    for (Count i=0; i<count; ++i) {
        const auto tensor = source.at(i);
        const auto sum = Kernel::add_count(pending.weights.total.count(), tensor.size.count());
        if (!sum) return std::unexpected(ManifestError::gguf_tensor_size_overflow);
        pending.weights.total = Bytes{*sum};
        pending.complete = pending.complete && detail::covers(payload, tensor);
        detail::classify(pending, tensor);
    }
    detail::dominant(pending.weights);
    return pending;
}
} // namespace nexus::next::v1

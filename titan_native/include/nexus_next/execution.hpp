#pragma once
#include "nexus_next/manifest.hpp"
#include "nexus_next/routing.hpp"
#include <array>
#include <optional>
#include <string_view>

namespace nexus::next::v1 {
enum class WeightMode : std::uint8_t { off, reference, fused };
enum class CacheType : std::uint8_t { f16, f32, q8_0, q4_0 };
enum class Residual : std::uint8_t { baseline, lean, repair };
enum class FpLane : std::uint8_t { automatic, stock, fused, prefetch };
enum class Stripes : std::uint8_t { automatic, off, on, adaptive };
enum class MapPolicy : std::uint8_t { automatic, legacy, demand };
enum class DensePolicy : std::uint8_t { legacy, anchor };
enum class DecodePolicy : std::uint8_t { legacy, bands };

template<class T> inline constexpr std::array<std::string_view,0> mode_labels{};
template<> inline constexpr auto mode_labels<WeightMode> = std::to_array<std::string_view>({"off","reference","fused"});
template<> inline constexpr auto mode_labels<CacheType> = std::to_array<std::string_view>({"f16","f32","q8_0","q4_0"});
template<> inline constexpr auto mode_labels<Residual> = std::to_array<std::string_view>({"baseline","lean","repair"});
template<> inline constexpr auto mode_labels<FpLane> = std::to_array<std::string_view>({"auto","stock","fused","prefetch"});
template<> inline constexpr auto mode_labels<Stripes> = std::to_array<std::string_view>({"auto","off","on","adaptive"});
template<> inline constexpr auto mode_labels<MapPolicy> = std::to_array<std::string_view>({"auto","legacy","demand"});
template<> inline constexpr auto mode_labels<DensePolicy> = std::to_array<std::string_view>({"legacy","anchor"});
template<> inline constexpr auto mode_labels<DecodePolicy> = std::to_array<std::string_view>({"legacy","bands"});

template<class T> concept ExecutionMode = mode_labels<T>.size() != 0;
template<ExecutionMode T>
[[nodiscard]] constexpr std::optional<T> read_mode(std::string_view label) noexcept {
    for (std::size_t n=0; n<mode_labels<T>.size(); ++n)
        if (mode_labels<T>[n] == label) return static_cast<T>(n);
    return std::nullopt;
}
template<ExecutionMode T>
[[nodiscard]] constexpr std::string_view mode_name(T value) noexcept {
    const auto index = static_cast<std::size_t>(value);
    return index < mode_labels<T>.size() ? mode_labels<T>[index] : std::string_view{};
}

struct CachePair final {
    CacheType k=CacheType::f16, v=CacheType::f16;
    constexpr bool operator==(const CachePair&) const noexcept = default;
};
struct Precision final {
    WeightMode weights=WeightMode::off;
    CachePair kv{};
    Residual residual=Residual::baseline;
    bool float_only=false, repack=true;
    constexpr bool operator==(const Precision&) const noexcept = default;
};
struct CpuOptions final {
    FpLane lane=FpLane::automatic;
    Stripes stripes=Stripes::automatic;
    int threads=4;
    bool explicit_threads=false, pool=false;
    constexpr bool operator==(const CpuOptions&) const noexcept = default;
};
struct GenerationOptions final {
    Geometry frame{2048,64,32,0};
    bool diagnose=false, stock=false, graph=false;
    constexpr bool operator==(const GenerationOptions&) const noexcept = default;
};
struct GpuOptions final {
    bool tile=false, split=false, explicit_layers=false, needs_vulkan=false;
    constexpr bool operator==(const GpuOptions&) const noexcept = default;
};
struct WindowCaps final {
    MiB dense{}, expert{}, working{};
    constexpr bool operator==(const WindowCaps&) const noexcept = default;
};
struct Windows final {
    WindowCaps caps{};
    MapPolicy mapping=MapPolicy::automatic;
    DensePolicy dense=DensePolicy::legacy;
    DecodePolicy decode=DecodePolicy::legacy;
    constexpr bool operator==(const Windows&) const noexcept = default;
};
struct ExecutionRequest final {
    Precision precision{};
    CpuOptions cpu{};
    GenerationOptions generation{};
    GpuOptions gpu{};
    Windows windows{};
    constexpr bool operator==(const ExecutionRequest&) const noexcept = default;
};
struct FamilyTraits final {
    RoutePlan plan=RoutePlan::plain;
    bool qwen4exp=false, stateful=false, rollback=false, chat=false;
};
struct ModelFootprint final {
    Bytes bytes{};
    std::uint32_t context{};
    ExpertPair experts{};
    bool complete=true, quantized=false;
};
/// Заимствования действуют только до конца синхронного вызова.
struct ExecutionModel final {
    FamilyTraits family;
    ModelFootprint data;
    const std::map<std::string,Count>& histogram;
    std::span<const Signed> rows;
    struct LayoutFlags final { std::string_view output; bool f16=false, excluded=false; } layout;
};
struct CpuTraits final {
    bool stripes=false;
    std::string_view isa="unknown";
    int fp_rows=0, weight_mode=0;
};
struct ExecutionDevice final {
    CpuTraits cpu{};
    bool gpu=false, vulkan=false, tiled=false;
};

enum class ProfileCode : std::uint8_t {
    invalid_profile, invalid_threads, invalid_windows, invalid_experts, invalid_frame, invalid_draft,
    incompatible_samplers, unpaired_f32, truncated, float_storage, float_dense, float_kv, split,
    no_rollback, top1, vk_unavailable, vk_head, weight_storage, weight_native, residual, float_lane,
    no_stripes, adaptive, expert_window, bands, anchor, dense_window, expert_reserve, dense_reserve,
    reason_limit
};
struct ProfileFailure final {
    ProfileCode code;
    std::string detail{};
    bool operator==(const ProfileFailure&) const = default;
};
[[nodiscard]] std::string_view reason(ProfileCode) noexcept;

class Explanations final {
    std::array<std::string_view,32> entries_{};
    std::size_t used_{};
    bool overflow_=false;
public:
    /// Добавляются только константные метки с временем жизни всей программы.
    void add(std::string_view label) noexcept {
        if (used_ == entries_.size()) { overflow_=true; return; }
        entries_[used_++] = label;
    }
    [[nodiscard]] bool overflowed() const noexcept { return overflow_; }
    [[nodiscard]] std::span<const std::string_view> view() const & noexcept {
        return {entries_.data(),used_};
    }
    std::span<const std::string_view> view() const && = delete;
    constexpr bool operator==(const Explanations&) const noexcept = default;
};
struct ExecutionPlan final {
    ExecutionRequest effective;
    Count candidates{};
    Explanations notes{};
    constexpr bool operator==(const ExecutionPlan&) const noexcept = default;
};
using ExecutionResult = std::expected<ExecutionPlan, ProfileFailure>;
using RowCount = Count (*)(std::span<const Signed>, int) noexcept;
template<class T>
concept RowCountV1 = requires {
    requires T::version == 1;
    requires std::same_as<decltype(&T::count),RowCount>;
};
namespace detail {
[[nodiscard]] ExecutionResult resolve_execution(ExecutionRequest, const ExecutionModel&, ExecutionDevice, RowCount);
}
template<RowCountV1 Rows>
struct Planner final {
    static constexpr int version = 1;
    [[nodiscard]] static ExecutionResult resolve(ExecutionRequest request, const ExecutionModel& model,
                                                 ExecutionDevice device) {
        return detail::resolve_execution(request,model,device,Rows::count);
    }
};
template<class T>
concept ExecutionV1 = requires {
    requires T::version == 1;
    requires std::same_as<decltype(&T::resolve),ExecutionResult (*)(ExecutionRequest,const ExecutionModel&,ExecutionDevice)>;
};
template<ExecutionV1 Policy>
[[nodiscard]] ExecutionResult plan_execution(ExecutionRequest request, const ExecutionModel& model,
                                              ExecutionDevice device) {
    return Policy::resolve(request,model,device);
}
} // namespace nexus::next::v1

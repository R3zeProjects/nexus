#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nexus::next::v1 {
enum class RoutePlan : std::uint8_t { plain, transformer, local_gpt, routed, recurrent, qwen4 };
struct FamilyRule final {
    std::string name;
    std::vector<std::string> architectures;
    RoutePlan plan = RoutePlan::plain;
    bool operator==(const FamilyRule&) const = default;
};
struct Features final {
    bool recognized = true, causal = true, diffusion = false, stateful = false, experts = false;
};
struct FamilyInput final {
    std::string_view architecture, kind;
    Features features;
};

enum class FamilyError : std::uint8_t {
    invalid_dispatch_rule, duplicate_dispatch_architecture, unsupported_noncausal_or_auxiliary_model,
    unsupported_gguf_architecture, variant_mismatch
};
struct FamilyFailure final {
    FamilyError error;
    std::string expected{};
    bool operator==(const FamilyFailure&) const = default;
};
template<class T> using FamilyResult = std::expected<T,FamilyFailure>;

template<class R>
concept RegistryV1 = std::semiregular<R> && requires(R& catalog, const R& view, FamilyInput input, std::string_view requested) {
    requires R::version == 1;
    { R::standard() } -> std::same_as<R>;
    { catalog.add(FamilyRule{}) } -> std::same_as<FamilyResult<void>>;
    { view.choose(input,requested) } -> std::same_as<FamilyResult<FamilyRule>>;
    { view.rules() } noexcept -> std::same_as<std::span<const FamilyRule>>;
};

/// Составление до публикации каталога; после публикации допускаются параллельные чтения.
class Families final {
    std::vector<FamilyRule> rules_;
public:
    static constexpr int version = 1;
    Families() = default;
    Families(const Families&) = default;
    Families(Families&&) noexcept = default;
    Families& operator=(Families value) noexcept {
        rules_.swap(value.rules_);
        return *this;
    }
    ~Families() = default;
    [[nodiscard]] static Families standard();
    [[nodiscard]] FamilyResult<void> add(FamilyRule rule);
    /// Заимствование действует до изменения каталога.
    [[nodiscard]] std::span<const FamilyRule> rules() const & noexcept { return rules_; }
    std::span<const FamilyRule> rules() const && = delete;
    /// Независимая копия для передачи за пределы времени жизни каталога.
    [[nodiscard]] FamilyResult<FamilyRule> choose(FamilyInput, std::string_view requested) const;
};
static_assert(RegistryV1<Families>);

/// Вариант B. Те же правила приёма, отдельный индекс для неизменяемого каталога.
class IndexedFamilies final {
    Families table_;
    std::vector<std::pair<std::string,std::size_t>> index_;
    explicit IndexedFamilies(Families table);
public:
    static constexpr int version = 1;
    IndexedFamilies() = default;
    IndexedFamilies(const IndexedFamilies&) = default;
    IndexedFamilies(IndexedFamilies&&) noexcept = default;
    IndexedFamilies& operator=(IndexedFamilies value) noexcept {
        table_ = std::move(value.table_);
        index_.swap(value.index_);
        return *this;
    }
    ~IndexedFamilies() = default;
    [[nodiscard]] static IndexedFamilies standard();
    [[nodiscard]] FamilyResult<void> add(FamilyRule rule);
    [[nodiscard]] std::span<const FamilyRule> rules() const & noexcept { return table_.rules(); }
    std::span<const FamilyRule> rules() const && = delete;
    [[nodiscard]] FamilyResult<FamilyRule> choose(FamilyInput, std::string_view requested) const;
};
static_assert(RegistryV1<IndexedFamilies>);

struct DeviceView final {
    std::string_view name, backend;
    bool gpu;
};
struct DeviceIntent final {
    bool budget = false;
    std::string_view pinned{};
    bool vulkan = false, experts = false, explicit_layers = false;
    [[nodiscard]] constexpr bool requires_gpu() const noexcept {
        return !pinned.empty() || vulkan || experts || explicit_layers;
    }
};
enum class DeviceReason : std::uint8_t { gpu, no_gpu_budget_using_cpu, no_discrete_gpu_using_cpu };
enum class DeviceError : std::uint8_t {
    requested_gpu_unavailable, missing_cpu_backend, device_requires_gpu_budget
};
struct DeviceRoute final {
    std::size_t index;
    DeviceReason reason;
    constexpr bool operator==(const DeviceRoute&) const noexcept = default;
};
using DeviceList = std::span<const DeviceView>;
using DeviceResult = std::expected<DeviceRoute,DeviceError>;
template<class T>
concept DevicePolicyV1 = requires {
    requires T::version == 1;
    requires std::same_as<decltype(&T::select), DeviceResult (*)(DeviceIntent, DeviceList) noexcept>;
};
template<DevicePolicyV1 Policy>
[[nodiscard]] DeviceResult select_device(DeviceIntent intent, DeviceList devices) noexcept {
    if (!intent.budget && !intent.pinned.empty())
        return std::unexpected(DeviceError::device_requires_gpu_budget);
    return Policy::select(intent,devices);
}
} // namespace nexus::next::v1

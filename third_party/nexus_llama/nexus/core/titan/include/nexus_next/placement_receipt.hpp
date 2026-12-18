#pragma once
#include "nexus_next/model_source.hpp"
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace nexus::next::v1 {
/// Ключи заимствованы только для локального сравнения идентичности. В отчёт адреса не попадают.
struct BackingView final {
    std::uintptr_t key{};
    std::string_view name="unbacked";
    bool accelerator=false, host=false;
    [[nodiscard]] constexpr bool gpu() const noexcept { return key && accelerator && !host; }
};
struct BufferView final {
    BackingView backing;
    Bytes model,context,compute;
};
struct WeightView final {
    std::uintptr_t identity{};
    bool alias=false;
    std::string_view name;
    BackingView backing;
    Bytes size;
};
struct PlacedWeight final {
    std::string group,buffer;
    bool gpu;
    Bytes size;
    bool operator==(const PlacedWeight&) const=default;
};
struct PlacementReceipt final {
    Bytes gpu_model{},gpu_all{},gpu_logical{},total_logical{};
    std::vector<PlacedWeight> weights;
    bool operator==(const PlacementReceipt&) const=default;
};

[[nodiscard]] inline std::string weight_group(std::string_view name) {
    if (name.starts_with("blk.")) {
        auto group=std::string{name.substr(0,name.find('.',4))};
        if (name.contains("_exps.")) group+=".experts";
        return group;
    }
    if (name.starts_with("output")) return "head";
    if (name.contains("token_embd")) return "input";
    return "other";
}

/// Физические и логические байты намеренно не складываются друг с другом.
template<AddV1 Kernel>
[[nodiscard]] LoadResult<PlacementReceipt> account_model(bool selected_gpu,
        std::span<const BufferView> buffers, std::span<const WeightView> tensors) {
    using E=LoadError;
    const auto add=[](Bytes& into,Bytes n) noexcept {
        const auto sum=Kernel::add_count(into.count(),n.count());
        if (!sum) return false;
        into=Bytes{*sum};
        return true;
    };
    PlacementReceipt report;
    Bytes host{};
    for (const auto& item : buffers) {
        const bool gpu=item.backing.gpu();
        auto& destination=gpu ? report.gpu_all : host;
        if ((gpu && !add(report.gpu_model,item.model)) ||
            !add(destination,item.model) || !add(destination,item.context) || !add(destination,item.compute))
            return std::unexpected(E::accounting_overflow);
    }
    using Key=std::pair<std::string,std::uintptr_t>;
    std::map<Key,PlacedWeight> groups;
    std::set<std::uintptr_t> seen;
    for (const auto& tensor : tensors) {
        if (!tensor.identity || !seen.insert(tensor.identity).second || tensor.alias) continue;
        const auto& backing=tensor.backing;
        const auto group=weight_group(tensor.name);
        auto [it,created]=groups.try_emplace({group,backing.key},group,std::string{backing.name},
                                            backing.gpu(),Bytes{});
        auto& entry=it->second;
        if (!created && (entry.gpu!=backing.gpu() || entry.buffer!=backing.name))
            return std::unexpected(E::resource_check);
        if (!add(entry.size,tensor.size) || !add(report.total_logical,tensor.size) ||
            (backing.gpu() && !add(report.gpu_logical,tensor.size)))
            return std::unexpected(E::accounting_overflow);
    }
    if (selected_gpu && !report.gpu_model.count()) return std::unexpected(E::gpu_placement_missing);
    if (!selected_gpu && (report.gpu_all.count() || report.gpu_logical.count())) return std::unexpected(E::unexpected_gpu);
    report.weights.reserve(groups.size());
    for (auto& pair : groups) report.weights.push_back(std::move(pair.second));
    return report;
}
} // namespace nexus::next::v1

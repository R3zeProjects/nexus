#include "nexus_next/routing.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace nexus::next::v1 {
namespace {
using Error = FamilyError;
using enum RoutePlan;

bool reserved(std::string_view name) {
    constexpr std::array<std::string_view,5> labels{"auto","manual","state","moe","generic"};
    return std::ranges::find(labels,name) != labels.end();
}
bool binds(const FamilyRule& rule, std::string_view key) {
    return std::ranges::find(rule.architectures,key) != rule.architectures.end();
}
bool accepts(FamilyInput input) {
    if (input.kind != "model" || !input.features.causal || input.features.diffusion) return false;
    const auto name = input.architecture;
    constexpr std::array<std::string_view,5> excluded{"clip","t5","t5encoder","paddleocr","gemma4-assistant"};
    return !name.contains("bert") && !name.contains("embed") && std::ranges::find(excluded,name) == excluded.end();
}
FamilyRule fallback(Features features) {
    if (features.stateful) return {"state",{},recurrent};
    if (features.experts) return {"moe",{},routed};
    return {"generic",{},plain};
}
} // namespace

FamilyResult<void> Families::add(FamilyRule rule) {
    const auto duplicate_id = [&](const FamilyRule& old) { return old.name == rule.name; };
    if (rule.name.empty() || reserved(rule.name) || rule.architectures.empty() ||
        std::ranges::any_of(rules_,duplicate_id))
        return std::unexpected(FamilyFailure{Error::invalid_dispatch_rule});
    for (auto iter=rule.architectures.begin(); iter!=rule.architectures.end(); ++iter) {
        const auto bound = [&](const FamilyRule& old) { return binds(old,*iter); };
        if (iter->empty() || std::find(rule.architectures.begin(),iter,*iter) != iter ||
            std::ranges::any_of(rules_,bound))
            return std::unexpected(FamilyFailure{Error::duplicate_dispatch_architecture});
    }
    // Один контейнер владеет именем и всеми привязками. Не остаётся частичного индекса.
    rules_.push_back(std::move(rule));
    return {};
}

Families Families::standard() {
    Families result;
    result.rules_.reserve(6);
    auto install = [&](FamilyRule rule) {
        if (!result.add(std::move(rule))) throw std::logic_error("invalid_builtin_dispatch_rule");
    };
    install({"qwen",{"qwen","qwen2","qwen2moe","qwen2vl","qwen3","qwen3moe","qwen3vl",
                     "qwen3vlmoe","qwen3next","qwen35","qwen35moe"},transformer});
    install({"qwen4",{"qwen4exp"},qwen4});
    install({"llama",{"llama","llama4","mistral3","mistral4","mistral-large4"},transformer});
    install({"gpt",{"gpt2","gptj","gptneox","gpt-oss"},local_gpt});
    install({"gemma",{"gemma","gemma2","gemma3","gemma3n","gemma4"},transformer});
    install({"phi",{"phi2","phi3","phimoe"},transformer});
    return result;
}

namespace {
template<class Lookup>
FamilyResult<FamilyRule> select_family(FamilyInput input, std::string_view requested, Lookup lookup) {
    if (!accepts(input)) return std::unexpected(FamilyFailure{Error::unsupported_noncausal_or_auxiliary_model});
    if (input.architecture.empty() || !input.features.recognized)
        return std::unexpected(FamilyFailure{Error::unsupported_gguf_architecture});
    if (requested == "generic") return FamilyRule{"generic",{},plain};
    const auto* found = lookup(input.architecture);
    auto selected = found ? *found : fallback(input.features);
    if (requested != "auto" && requested != selected.name)
        return std::unexpected(FamilyFailure{Error::variant_mismatch,selected.name});
    return selected;
}
} // namespace

FamilyResult<FamilyRule> Families::choose(FamilyInput input, std::string_view requested) const {
    return select_family(input,requested,[&](std::string_view name) -> const FamilyRule* {
        for (const auto& rule : rules_) if (binds(rule,name)) return &rule;
        return nullptr;
    });
}

IndexedFamilies::IndexedFamilies(Families table) : table_(std::move(table)) {
    const auto entries = table_.rules();
    for (std::size_t i=0; i<entries.size(); ++i)
        for (const auto& key : entries[i].architectures) index_.emplace_back(key,i);
    std::ranges::sort(index_);
}
IndexedFamilies IndexedFamilies::standard() {
    return IndexedFamilies{Families::standard()};
}
FamilyResult<void> IndexedFamilies::add(FamilyRule rule) {
    auto staged = table_;
    auto inserted = staged.add(std::move(rule));
    if (!inserted) return inserted;
    static_assert(std::is_nothrow_move_assignable_v<IndexedFamilies>);
    *this = IndexedFamilies{std::move(staged)};
    return {};
}
FamilyResult<FamilyRule> IndexedFamilies::choose(FamilyInput input, std::string_view requested) const {
    return select_family(input,requested,[&](std::string_view name) -> const FamilyRule* {
        const auto pos = std::lower_bound(index_.begin(),index_.end(),name,
            [](const auto& row, std::string_view key) { return row.first < key; });
        if (pos == index_.end() || pos->first != name) return nullptr;
        return &table_.rules()[pos->second];
    });
}
} // namespace nexus::next::v1

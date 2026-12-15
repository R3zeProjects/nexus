#pragma once
#include "qwen2_detail.hpp"
#include <limits>

namespace titan::qwen2::v1::detail {
inline constexpr Id missing=std::numeric_limits<Id>::max();
enum class Role : std::uint8_t { normal=1, control=3, user=4, unused=5 };
struct Entry {
    Role role;
    std::string bytes;
};
using Key=std::uint64_t;
constexpr Key key(Id a,Id b) noexcept { return (Key{a}<<32U)|b; }
struct Merge { Key pair;Rule result; };
struct Index {
    std::vector<Entry> entries;
    std::vector<Merge> merges;
    std::array<Id,256> alphabet{};
    std::array<std::vector<Id>,256> markers;
    struct {Id bos{},eos{},start{};} ids;
    [[nodiscard]] std::optional<Rule> find(Id,Id) const noexcept;
};
} // namespace titan::qwen2::v1::detail

#pragma once

#include "qwen4_detail.hpp"

#include <array>
#include <limits>
#include <optional>
#include <string>

namespace titan::qwen4::v1::detail {
inline constexpr Id missing=std::numeric_limits<Id>::max();
enum class Role : std::uint8_t { normal=1,control=3,unused=5 };
struct Entry final { Role role;std::string bytes; };
using Key=std::uint64_t;
[[nodiscard]] constexpr Key key(Id left,Id right) noexcept { return (Key{left}<<32U)|right; }
struct Rule final { Id rank,token; };
struct Merge final { Key pair;Rule result; };
struct Index final {
    std::vector<Entry> entries;
    std::vector<Merge> merges;
    std::vector<Id> direct;
    std::array<Id,256> alphabet{};
    std::array<std::vector<Id>,256> markers;
    Controls control{};
    [[nodiscard]] std::optional<Rule> find(Id,Id) const noexcept;
    [[nodiscard]] Id exact(View bytes) const noexcept;
};
} // namespace titan::qwen4::v1::detail

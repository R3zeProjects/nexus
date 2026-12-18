#pragma once
#include "titan/catalog.hpp"

namespace titan::catalog::v1::detail {
struct Block final {
    View label{};
    Word values{};
    Word bytes{};
    nexus::next::v1::Storage storage{};
};
[[nodiscard]] Block block(Word code) noexcept;
[[nodiscard]] bool classify(Profile& profile) noexcept;
} // namespace titan::catalog::v1::detail

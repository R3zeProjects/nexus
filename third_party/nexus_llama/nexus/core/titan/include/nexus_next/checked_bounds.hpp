#pragma once

#include "nexus_next/scalar.hpp"
#include <limits>

namespace nexus::next::v1 {
/// Реализация A: не выполнять сложение до проверки допустимого диапазона.
struct CheckedBounds final {
    static constexpr int version = 1;

    [[nodiscard]] static constexpr Result<Signed> add_signed(Signed x, Signed y) noexcept {
        using Limits = std::numeric_limits<Signed>;
        if ((y > 0 && x > Limits::max() - y) || (y < 0 && x < Limits::min() - y)) {
            return std::unexpected(Error::overflow);
        }
        return x + y;
    }

    [[nodiscard]] static constexpr Result<Count> add_count(Count x, Count y) noexcept {
        if (x > std::numeric_limits<Count>::max() - y) {
            return std::unexpected(Error::overflow);
        }
        return x + y;
    }
};
static_assert(AddV1<CheckedBounds>);
} // namespace nexus::next::v1

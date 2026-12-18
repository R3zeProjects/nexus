#pragma once

#include "nexus_next/scalar.hpp"
#include <limits>

namespace nexus::next::v1 {
/// Реализация B: беззнаковое сложение по модулю 2^64 и анализ переноса.
struct CheckedBits final {
    static constexpr int version = 1;

    [[nodiscard]] static constexpr Result<Signed> add_signed(Signed x, Signed y) noexcept {
        constexpr Count sign = Count{1} << std::numeric_limits<Signed>::digits;
        const auto a = static_cast<Count>(x);
        const auto b = static_cast<Count>(y);
        const auto sum = a + b;
        // Выход за диапазон возможен только при одинаковом знаке операндов.
        if (((a ^ sum) & (b ^ sum) & sign) != 0) {
            return std::unexpected(Error::overflow);
        }
        return static_cast<Signed>(sum);
    }

    [[nodiscard]] static constexpr Result<Count> add_count(Count x, Count y) noexcept {
        const Count sum = x + y;
        if (sum < x) {
            return std::unexpected(Error::overflow);
        }
        return sum;
    }
};
static_assert(AddV1<CheckedBits>);
} // namespace nexus::next::v1

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <variant>

namespace nexus::next::v1 {

using Signed = std::int64_t;
using Count = std::uint64_t;
using Value = std::variant<Signed, Count, double, bool, std::string_view, std::byte>;

enum class Format : std::uint8_t { decimal, hexadecimal, binary };
enum class Error : std::uint8_t {
    empty, too_long, invalid_format, invalid_syntax, out_of_range,
    type_mismatch, unsupported_type, non_finite, overflow
};
template<class T> using Result = std::expected<T, Error>;

inline constexpr std::size_t max_scalar_bytes = 128;

/// Полный разбор ASCII заданного основания. Нет автоматического угадывания типа.
[[nodiscard]] Result<Signed> parse_integer(std::string_view, Format = Format::decimal) noexcept;
/// Конечный binary64, точка независимо от локали. Для real: FE_TONEAREST, без FTZ/DAZ.
[[nodiscard]] Result<double> parse_real(std::string_view) noexcept;
[[nodiscard]] Result<double> add_real(double, double) noexcept;

/// Точка подстановки: чистые функции без глобального состояния и исключений.
template<class T>
concept AddV1 = requires(Signed x, Count y) {
    requires T::version == 1;
    requires std::same_as<decltype(&T::add_signed), Result<Signed> (*)(Signed, Signed) noexcept>;
    requires std::same_as<decltype(&T::add_count), Result<Count> (*)(Count, Count) noexcept>;
    { T::add_signed(x, x) } noexcept -> std::same_as<Result<Signed>>;
    { T::add_count(y, y) } noexcept -> std::same_as<Result<Count>>;
};

/// Аргументы уже типизированы. Строки не преобразуются в числа неявно.
template<AddV1 Kernel>
[[nodiscard]] Result<Value> add(const Value& lhs, const Value& rhs) noexcept {
    if (lhs.index() != rhs.index()) {
        return std::unexpected(Error::type_mismatch);
    }
    if (auto* a = std::get_if<Signed>(&lhs)) {
        return Kernel::add_signed(*a, *std::get_if<Signed>(&rhs));
    }
    if (auto* a = std::get_if<Count>(&lhs)) {
        return Kernel::add_count(*a, *std::get_if<Count>(&rhs));
    }
    if (auto* a = std::get_if<double>(&lhs)) {
        return add_real(*a, *std::get_if<double>(&rhs));
    }
    return std::unexpected(Error::unsupported_type);
}
} // namespace nexus::next::v1

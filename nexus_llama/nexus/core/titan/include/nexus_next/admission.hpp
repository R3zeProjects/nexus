#pragma once
#include "nexus_next/scalar.hpp"
#include <cstdint>
#include <expected>
#include <string_view>

namespace nexus::next::v1 {
enum class Rejection : std::uint8_t {
    legacy_number, out_of_range, invalid_json_fields, invalid_limits, context_exceeded
};
template<class T> using Admission = std::expected<T, Rejection>;

/// Соглашение v0.7.4: десятичный CLI, ведущие пробелы, необязательный знак.
[[nodiscard]] Admission<int> cli_number(std::string_view text, int low, int high) noexcept;

/// Тег выражает состояние поля после разбора JSON, не тип во внешней библиотеке.
class Field final {
    enum class Kind : std::uint8_t { absent, wrong_type, negative, count };
    Kind kind_ = Kind::absent;
    Count value_{};
    constexpr Field(Kind tag, Count number) noexcept : kind_(tag), value_(number) {}
public:
    constexpr Field() noexcept = default;
    [[nodiscard]] static constexpr Field invalid() noexcept { return {Kind::wrong_type, 0}; }

    template<class T> requires (std::same_as<T, Signed> || std::same_as<T, Count>)
    [[nodiscard]] static constexpr Field integer(T number) noexcept {
        if constexpr (std::same_as<T, Signed>) {
            if (number < 0) return {Kind::negative, 0};
        }
        return {Kind::count, static_cast<Count>(number)};
    }

    [[nodiscard]] constexpr bool wrong_type() const noexcept { return kind_ == Kind::wrong_type; }
    [[nodiscard]] Admission<int> positive(int fallback, int upper) const noexcept;
};

struct RequestLimits final {
    int max_tokens;
    int timeout_ms;
    constexpr bool operator==(const RequestLimits&) const noexcept = default;
};

enum class ContextSource : std::uint8_t { requested, resolved };
[[nodiscard]] Admission<int> timeout_ms(Field field) noexcept;
[[nodiscard]] Admission<RequestLimits> admit(Field tokens, Field timeout, int context,
    ContextSource source = ContextSource::requested) noexcept;
[[nodiscard]] constexpr bool valid_context(int context, ContextSource source) noexcept {
    if (context > 1048576) return false;
    if (source == ContextSource::requested) return context >= 64;
    // Dispatch может сузить контекст до длины, указанной в метаданных GGUF.
    return source == ContextSource::resolved && context >= 2;
}

/// Никакого сложения size_t до проверки переноса.
template<AddV1 Kernel>
[[nodiscard]] constexpr Admission<Count> window(Count prompt, int reserve, int context,
        ContextSource source = ContextSource::requested) noexcept {
    if (!valid_context(context, source) || reserve < 1 || reserve >= context)
        return std::unexpected(Rejection::invalid_limits);
    const auto sum = Kernel::add_count(prompt, static_cast<Count>(reserve));
    if (!sum || *sum > static_cast<Count>(context))
        return std::unexpected(Rejection::context_exceeded);
    return *sum;
}
} // namespace nexus::next::v1

#include "nexus_next/admission.hpp"
#include <array>
#include <cstring>

namespace nexus::next::v1 {
Admission<int> cli_number(std::string_view text, int low, int high) noexcept {
    if (low > high) return std::unexpected(Rejection::invalid_limits);
    const auto first = text.find_first_not_of(" \t\n\v\f\r");
    if (first == std::string_view::npos) return std::unexpected(Rejection::legacy_number);
    text.remove_prefix(first);
    const bool negative = text.starts_with('-');
    if (negative || text.starts_with('+')) text.remove_prefix(1);
    std::size_t digits = 0;
    while (digits < text.size() && text[digits] >= '0' && text[digits] <= '9') ++digits;
    if (!digits) return std::unexpected(Rejection::legacy_number);
    auto significant = text.substr(0, digits);
    while (significant.size() > 1 && significant.front() == '0') significant.remove_prefix(1);
    if (significant.size() > 19) return std::unexpected(Rejection::legacy_number);

    std::array<char, 20> signed_text{};
    if (negative) {
        signed_text[0] = '-';
        std::memcpy(signed_text.data() + 1, significant.data(), significant.size());
        significant = std::string_view{signed_text.data(), significant.size() + 1};
    }
    const auto parsed = parse_integer(significant);
    if (!parsed) return std::unexpected(Rejection::legacy_number);
    if (digits != text.size() || *parsed < low || *parsed > high)
        return std::unexpected(Rejection::out_of_range);
    return static_cast<int>(*parsed);
}

Admission<int> Field::positive(int fallback, int upper) const noexcept {
    if (wrong_type()) return std::unexpected(Rejection::invalid_json_fields);
    if (kind_ == Kind::absent) {
        if (fallback < 1 || fallback > upper) return std::unexpected(Rejection::invalid_limits);
        return fallback;
    }
    if (kind_ != Kind::count || upper < 1 || value_ < 1 || value_ > static_cast<Count>(upper))
        return std::unexpected(Rejection::invalid_limits);
    return static_cast<int>(value_);
}

Admission<int> timeout_ms(Field field) noexcept {
    return field.positive(120000, 86400000);
}

Admission<RequestLimits> admit(Field tokens, Field timeout, int context, ContextSource source) noexcept {
    if (tokens.wrong_type() || timeout.wrong_type())
        return std::unexpected(Rejection::invalid_json_fields);
    if (!valid_context(context, source)) return std::unexpected(Rejection::invalid_limits);
    const auto n = tokens.positive(32, context - 1);
    if (!n) return std::unexpected(n.error());
    const auto t = timeout_ms(timeout);
    if (!t) return std::unexpected(t.error());
    return RequestLimits{*n, *t};
}
} // namespace nexus::next::v1

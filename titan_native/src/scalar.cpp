#include "nexus_next/scalar.hpp"

#include <charconv>
#include <cmath>
#include <limits>
#include <system_error>

#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
#error "Nexus Next scalar/v1 requires IEEE-754 semantics"
#endif

namespace nexus::next::v1 {
namespace {
static_assert(std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53);

bool consume_digits(std::string_view& text) noexcept {
    const auto before = text.size();
    while (!text.empty() && text.front() >= '0' && text.front() <= '9') {
        text.remove_prefix(1);
    }
    return before != text.size();
}

void consume_sign(std::string_view& text) noexcept {
    if (text.starts_with('+') || text.starts_with('-')) {
        text.remove_prefix(1);
    }
}

bool real_grammar(std::string_view text) noexcept {
    consume_sign(text);
    if (!consume_digits(text)) return false;
    if (text.starts_with('.')) {
        text.remove_prefix(1);
        if (!consume_digits(text)) return false;
    }
    if (text.starts_with('e') || text.starts_with('E')) {
        text.remove_prefix(1);
        consume_sign(text);
        if (!consume_digits(text)) return false;
    }
    return text.empty();
}
} // namespace

Result<Signed> parse_integer(std::string_view text, Format format) noexcept {
    if (text.empty()) return std::unexpected(Error::empty);
    if (text.size() > max_scalar_bytes) return std::unexpected(Error::too_long);
    const bool negative = text.front() == '-';
    consume_sign(text);

    int base = 10;
    switch (format) {
    case Format::decimal: break;
    case Format::hexadecimal:
        if (!text.starts_with("0x") && !text.starts_with("0X"))
            return std::unexpected(Error::invalid_syntax);
        text.remove_prefix(2);
        base = 16;
        break;
    case Format::binary:
        if (!text.starts_with("0b") && !text.starts_with("0B"))
            return std::unexpected(Error::invalid_syntax);
        text.remove_prefix(2);
        base = 2;
        break;
    default: return std::unexpected(Error::invalid_format);
    }
    if (text.empty()) return std::unexpected(Error::invalid_syntax);
    Count magnitude{};
    const auto end = text.data() + text.size();
    const auto [pos, ec] = std::from_chars(text.data(), end, magnitude, base);
    if (pos != end || ec == std::errc::invalid_argument)
        return std::unexpected(Error::invalid_syntax);

    constexpr auto max = static_cast<Count>(std::numeric_limits<Signed>::max());
    if (ec != std::errc{} || magnitude > max + static_cast<Count>(negative))
        return std::unexpected(Error::out_of_range);
    if (magnitude > max) return std::numeric_limits<Signed>::min();
    const auto value = static_cast<Signed>(magnitude);
    return negative ? -value : value;
}

Result<double> parse_real(std::string_view text) noexcept {
    if (text.empty()) return std::unexpected(Error::empty);
    if (text.size() > max_scalar_bytes) return std::unexpected(Error::too_long);
    if (!real_grammar(text)) return std::unexpected(Error::invalid_syntax);
    if (text.starts_with('+')) text.remove_prefix(1);
    double value{};
    const auto end = text.data() + text.size();
    const auto [pos, ec] = std::from_chars(text.data(), end, value, std::chars_format::general);
    if (pos != end || ec == std::errc::invalid_argument)
        return std::unexpected(Error::invalid_syntax);
    if (ec != std::errc{} || !std::isfinite(value))
        return std::unexpected(Error::out_of_range);
    return value;
}

Result<double> add_real(double x, double y) noexcept {
    if (!std::isfinite(x) || !std::isfinite(y)) return std::unexpected(Error::non_finite);
    const double sum = x + y;
    if (!std::isfinite(sum)) return std::unexpected(Error::overflow);
    return sum;
}
} // namespace nexus::next::v1

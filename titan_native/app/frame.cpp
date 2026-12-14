#include "titan/control.hpp"

#include <charconv>
#include <cstddef>
#include <system_error>

namespace titan::control::v1 {
namespace {
using View = std::string_view;
using Error = wire::Reject;
constexpr auto malformed = std::unexpected(Error::invalid_json);

constexpr bool digit(char c) noexcept { return c >= '0' && c <= '9'; }
constexpr bool letter(char c) noexcept { return c >= 'a' && c <= 'z'; }

// A single pass over a bounded, flat envelope. It never builds a JSON tree.
class Cursor final {
    View left_;

    [[nodiscard]] bool hex4(unsigned& value) noexcept {
        if (left_.size() < 4) return false;
        const auto* begin = left_.data();
        const auto [end, error] = std::from_chars(begin, begin + 4, value, 16);
        if (error != std::errc{} || end != begin + 4) return false;
        left_.remove_prefix(4);
        return true;
    }

    [[nodiscard]] bool escape() noexcept {
        if (left_.empty()) return false;
        const char c = left_.front();
        left_.remove_prefix(1);
        if (c != 'u') return View{"\"\\/bfnrt"}.find(c) != View::npos;
        unsigned point{};
        if (!hex4(point)) return false;
        if (point < 0xd800U || point > 0xdfffU) return true;
        if (point >= 0xdc00U || !take('\\') || !take('u')) return false;
        return hex4(point) && point >= 0xdc00U && point <= 0xdfffU;
    }

    [[nodiscard]] bool continuation(unsigned first) noexcept {
        if (first < 0xc2U || first > 0xf4U) return false;
        const auto count = first <= 0xdfU ? 1U : first <= 0xefU ? 2U : 3U;
        if (left_.size() < count) return false;
        const auto second = static_cast<unsigned char>(left_.front());
        if ((first == 0xe0U && second < 0xa0U) || (first == 0xedU && second >= 0xa0U)
            || (first == 0xf0U && second < 0x90U) || (first == 0xf4U && second >= 0x90U))
            return false;
        for (unsigned i = 0; i < count; ++i) {
            if ((static_cast<unsigned char>(left_[i]) & 0xc0U) != 0x80U) return false;
        }
        left_.remove_prefix(count);
        return true;
    }

public:
    explicit Cursor(View input) noexcept : left_(input) {}
    [[nodiscard]] bool empty() const noexcept { return left_.empty(); }
    void blanks() noexcept {
        while (!empty() && (left_.front() == ' ' || left_.front() == '\t' || left_.front() == '\r'))
            left_.remove_prefix(1);
    }
    [[nodiscard]] bool take(char c) noexcept {
        if (!left_.starts_with(c)) return false;
        left_.remove_prefix(1);
        return true;
    }

    [[nodiscard]] View word() noexcept {
        if (!take('"') || empty() || !letter(left_.front())) return {};
        const auto start = left_;
        while (!empty() && (letter(left_.front()) || digit(left_.front()) || left_.front() == '_'))
            left_.remove_prefix(1);
        const auto length = start.size() - left_.size();
        if (length > 48 || !take('"')) return {};
        return start.substr(0, length);
    }

    [[nodiscard]] std::optional<std::uint64_t> integer() noexcept {
        if (empty() || !digit(left_.front())) return {};
        std::uint64_t value{};
        const auto* begin = left_.data();
        const auto [end, error] = std::from_chars(begin, begin + left_.size(), value, 10);
        if (error != std::errc{} || (*begin == '0' && end != begin + 1)) return {};
        left_.remove_prefix(static_cast<std::size_t>(end - begin));
        blanks();
        if (!left_.starts_with(',') && !left_.starts_with('}')) return {};
        return value;
    }

    [[nodiscard]] bool discard_string() noexcept {
        if (!take('"')) return false;
        while (!empty()) {
            const auto c = static_cast<unsigned char>(left_.front());
            left_.remove_prefix(1);
            if (c == '"') return true;
            if (c < 0x20U || (c == '\\' && !escape()) || (c >= 0x80U && !continuation(c))) return false;
        }
        return false;
    }
};
} // namespace

std::expected<Request, wire::Reject> parse(std::string_view line) noexcept {
    if (line.size() > wire::max_line) return std::unexpected(Error::line_too_large);
    Cursor cursor{line};
    cursor.blanks();
    if (!cursor.take('{')) return malformed;
    Request result{};
    View payload;
    for (;;) {
        cursor.blanks();
        const auto key = cursor.word();
        cursor.blanks();
        if (key.empty() || !cursor.take(':')) return malformed;
        cursor.blanks();
        if (key == "op" && result.op.empty()) {
            result.op = cursor.word();
            if (result.op.empty()) return malformed;
        } else if (key == "id" && !result.id) {
            result.id = cursor.integer();
            if (!result.id) return std::unexpected(Error::invalid_id);
        } else if ((key == "prompt" || key == "model") && payload.empty()) {
            if (!cursor.discard_string()) return malformed;
            payload = key;
        } else {
            return malformed;
        }
        cursor.blanks();
        if (cursor.take('}')) break;
        if (!cursor.take(',')) return malformed;
    }
    cursor.blanks();
    if (!cursor.empty() || result.op.empty()) return malformed;
    if (payload == "prompt" && result.op != "generate") return malformed;
    if (payload == "model" && result.op != "load_model" && result.op != "open_gguf") return malformed;
    return result;
}
} // namespace titan::control::v1

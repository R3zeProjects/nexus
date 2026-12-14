#pragma once

#include "titan/catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>

namespace titan::chat::v1 {
using View=std::string_view;
enum class Lookup : std::uint8_t { ordered,scan };
enum class Status : std::uint8_t { missing,unsupported,ready };
enum class Error : std::uint8_t {
    invalid_prompt,invalid_system,invalid_utf8,input_limit,missing_chat_template,
    unsupported_chat_template,unsupported_system_role,reasoning_effort_requires_qwen4_chat,
    system_requires_chat,cancelled,allocation_failed,internal_error
};
[[nodiscard]] View reason(Error) noexcept;
[[nodiscard]] std::size_t count() noexcept;

using Formatted=std::expected<std::string,Error>;
/// A small stable index for this build only. No references to caller or GGUF memory.
class Plan final {
    std::uint8_t slot_=0;
    explicit constexpr Plan(std::uint8_t id) noexcept:slot_(id) {}
    friend Plan identify(std::optional<View>,Lookup) noexcept;
    friend Formatted render(Plan,View,View,std::stop_token) noexcept;
public:
    constexpr Plan() noexcept=default;
    [[nodiscard]] Status status() const noexcept;
    /// Empty unless ready. Nonempty names reference immutable static storage.
    [[nodiscard]] View name() const noexcept;
};

/// Only literal built-in names are allowed. No source evaluation or substring matching.
[[nodiscard]] Plan identify(std::optional<View>,Lookup = Lookup::ordered) noexcept;
[[nodiscard]] Plan inspect(const titan::catalog::v1::Catalog&,Lookup = Lookup::ordered) noexcept;
/// Format exactly one user turn with optional system content; no history or tokenization.
[[nodiscard]] Formatted render(Plan,View user,View system={},std::stop_token = {}) noexcept;
} // namespace titan::chat::v1

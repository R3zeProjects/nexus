#pragma once
#include "titan/completion.hpp"

#include <optional>

namespace titan::completion::v1 {
/// Activated only for a new v6 owner. TTL is measured from insertion, not access.
struct AnswerOptions final {
    Count bytes{},ttl_ms{};
    std::optional<cpu::Checkpoints> journal{};
    bool delta{};
};
struct AnswerState final {
    Count count{},bytes{},capacity{};
    bool operator==(const AnswerState&) const = default;
};
} // namespace titan::completion::v1

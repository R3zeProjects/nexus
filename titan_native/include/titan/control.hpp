#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <streambuf>
#include <string_view>

#include "nexus_next/session.hpp"
#include "nexus_next/wire.hpp"

namespace titan::control::v1 {
namespace wire = nexus::next::v1::wire;
namespace session = nexus::next::v1::session;
enum class Profile : std::uint8_t {direct, staged};
enum class Failure : std::uint8_t {not_implemented, counter_exhausted, invalid_operation};

struct Request final {
    std::string_view op;  // borrowed only until the next input line
    std::optional<std::uint64_t> id;
};
struct Counters final {
    std::uint64_t epoch{}, statuses{};
    bool operator==(const Counters&) const = default;
};

/// Restricted control grammar. No payload storage or I/O; never a model parser.
[[nodiscard]] std::expected<Request, wire::Reject> parse(std::string_view line) noexcept;
/// Pure transition. The caller publishes only a successful state.
[[nodiscard]] std::expected<Counters, Failure> advance(session::Operation op, Counters state) noexcept;
void capabilities(std::streambuf& target);
void serve(std::streambuf& source, std::streambuf& target, Profile profile);
} // namespace titan::control::v1

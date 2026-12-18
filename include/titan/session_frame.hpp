#pragma once
#include "nexus_next/session.hpp"
#include "nexus_next/wire.hpp"

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace titan::service::v1 {
namespace route=nexus::next::v1::session;
using Count=std::uint64_t;
using View=std::string_view;
using Id=std::variant<std::monostate,Count,std::int64_t,std::string>;
enum class Error : std::uint8_t {
    invalid_json, invalid_id, invalid_json_fields, line_too_large, not_implemented,
    unknown_operation, counter_exhausted, allocation_failed, internal_error
};
template<class T> using Result=std::expected<T,Error>;
enum class Action : std::uint8_t { generate, status, reset, quit, audit };
struct Flags final {
    bool supplied{},unsupported{},stream{};
    int timeout_ms{}; // positive only after parse_live
    bool reuse=true,reset=false; // v3 and v4
    bool restore_only=false; // v4/v5
    bool audit=false; // strict v5 audit grammar only
    bool cache=true; // consumed only by an explicit v6 owner
    std::string space{};
    bool chat=false; // v7 only
    std::optional<std::string> system{},effort{};
};
struct Request final {
    std::string op="generate";
    Id id{};
    std::optional<std::string> prompt{};
    std::optional<Count> steps{};
    Flags flags{};
};
struct Counters final {
    Count epoch{},completed{};
    bool operator==(const Counters&) const = default;
};

[[nodiscard]] View reason(Error) noexcept;
/// Flat bounded session grammar. A syntax error does not retain a partial id.
[[nodiscard]] Result<Request> parse(View line) noexcept;
/// Strict v2 grammar. v1 cannot authorize an active stream or a timeout.
[[nodiscard]] Result<Request> parse_live(View line) noexcept;
/// Strict v3 grammar. Enables reuse and per-request reset, not chat or answer caches.
[[nodiscard]] Result<Request> parse_prefix(View line) noexcept;
/// Explicit v4 only. Restore from a strict, private, raw K/V snapshot.
[[nodiscard]] Result<Request> parse_checkpoints(View line) noexcept;
/// Explicit v5 only. Allows audit_snapshots with just id and timeout_ms.
[[nodiscard]] Result<Request> parse_delta(View line) noexcept;
/// v6 admits a namespace and exact answer reuse. Snapshot options are negotiated at startup.
[[nodiscard]] Result<Request> parse_answers(View line,bool snapshots,bool delta) noexcept;
/// v7 can use any one of the negotiated v2..v6 retention policies.
struct Retention final { bool prefix,snapshots,delta,answers; };
[[nodiscard]] Result<Request> parse_turn(View line,Retention) noexcept;
namespace detail {
[[nodiscard]] Result<Action> admit_request(const Request&,route::Lookup) noexcept;
}
template<route::RouteV1 Rule>
[[nodiscard]] Result<Action> admit(const Request& request) noexcept {
    return detail::admit_request(request,&Rule::find);
}
/// Propose state for successful publication only.
[[nodiscard]] Result<Counters> advance(Counters,Action) noexcept;
} // namespace titan::service::v1

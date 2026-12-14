#pragma once
#include "titan/control.hpp"
#include "titan/checkpoints.hpp"
#include "titan/answer_options.hpp"

#include <optional>
#include <streambuf>
#include <string_view>

namespace titan::service::v1 {
using Profile=titan::control::v1::Profile;

/// A single model, one independent plain-text command at a time. Returns a CLI status.
/// No retry on wire::Closed. A model-source failure terminates this session.
int serve(std::streambuf& source,std::streambuf& target,std::string_view path,Profile);
/// Separate v2 endpoint. A client-supplied marker path controls this session only.
int serve_live(std::streambuf& source,std::streambuf& target,std::string_view path,Profile,
               std::optional<std::string_view> marker);
struct PrefixOptions final {
    Profile profile;
    std::optional<std::string_view> marker;
    std::uint64_t bytes;
};
/// Opt-in v3. One process owns a single private prefix. No implicit history.
int serve_prefix(std::streambuf&,std::streambuf&,std::string_view,PrefixOptions);
/// Opt-in v4. Full, private snapshots have a second independent budget.
int serve_checkpoints(std::streambuf&,std::streambuf&,std::string_view,PrefixOptions,
                      titan::decoder::v1::Checkpoints);
/// Opt-in v5. Shared prefix cuts and audit, no external state import.
int serve_delta(std::streambuf&,std::streambuf&,std::string_view,PrefixOptions,
                titan::decoder::v1::Checkpoints);
/// v6 is a separate opt-in. No implicit answer table in v1–v5.
int serve_answers(std::streambuf&,std::streambuf&,std::string_view,PrefixOptions,
                  titan::completion::v1::AnswerOptions);
/// Live single-turn mode, by default without cross-request state.
/// model.bytes is used only when retain is explicitly true.
struct ChatOptions final {
    PrefixOptions model;
    bool retain{};
    std::optional<titan::decoder::v1::Checkpoints> journal{};
    bool delta{};
    std::optional<std::uint64_t> answer_bytes{};
    std::uint64_t ttl_ms{};
};
int serve_chat(std::streambuf&,std::streambuf&,std::string_view,ChatOptions);
} // namespace titan::service::v1

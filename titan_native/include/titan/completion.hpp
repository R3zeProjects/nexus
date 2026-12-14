#pragma once

#include "titan/chat.hpp"
#include "titan/decoder.hpp"
#include "titan/tokenizer.hpp"

#include <expected>
#include <variant>

namespace titan::completion::v1 {
namespace cpu=titan::decoder::v1;
namespace tok=titan::tokenizer::v1;
using View=std::string_view;
using Count=std::uint64_t;
using Token=std::uint32_t;
enum class Error : std::uint8_t {
    cancelled, store_closed, invalid_request, invalid_output_utf8, allocation_failed, internal_error,
    busy, model_retired
};
using Failure=std::variant<Error,tok::Error,cpu::Failure,titan::chat::v1::Error>;
[[nodiscard]] View reason(const Failure&) noexcept;

/// Nonempty provisional bytes. May split UTF-8. Never keep the borrowed view.
/// Returning false stops generation without retrying this or an earlier part.
struct ByteSinkV1 {
    static constexpr int version=1;
    [[nodiscard]] virtual bool append(View) noexcept=0;
protected:
    ~ByteSinkV1()=default;
};

struct Options final {
    Count bytes=cpu::Options{}.bytes; // active numerical payload and KV only
    cpu::num::ReductionV1 reduce=cpu::num::ordered;
    tok::nx::TextBuffer policy=tok::nx::TextBuffer::estimate;
};
enum class Disposition : std::uint8_t { bypassed, hit, stored, empty, no_space, no_memory };
struct Reply final {
    std::string output;
    std::vector<Token> ids;
    Count input_tokens{},kv_bytes{},workspace_bound_bytes{};
    bool stopped{};
    Count reused_tokens{},forwarded_tokens{};
    cpu::CheckpointWork checkpoints{};
    Disposition answer_state=Disposition::bypassed;
};
using Result=std::expected<Reply,Failure>;
[[nodiscard]] std::expected<void,tok::Error> validate_input(View prompt) noexcept;
/// Plain UTF-8 text, no templates. One independent continuation; no partial output on failure.
[[nodiscard]] Result generate(const cpu::wt::Store&,View prompt,Token steps,
                              Options = {},std::stop_token = {}) noexcept;
} // namespace titan::completion::v1

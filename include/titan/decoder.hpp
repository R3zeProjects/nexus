#pragma once

#include "titan/numeric.hpp"
#include "titan/checkpoints.hpp"

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

namespace titan::decoder::v1 {
namespace num = titan::numeric::v1;
namespace wt = titan::weights::v1;
using Count = std::uint64_t;
using Token = std::uint32_t;
using View = std::string_view;
using Prompt = std::span<const Token>;
inline constexpr Count max_context=4096;
inline constexpr Token max_steps=256;
inline constexpr Count max_budget=Count{1}<<30;

enum class Error : std::uint8_t {
    cancelled, store_closed, invalid_request, invalid_limits, unsupported_architecture,
    unsupported_feature, invalid_metadata, invalid_tensor, unsupported_layout, invalid_id,
    context_exceeded, budget_exhausted, numeric, arithmetic, allocation_failed, internal_error,
    sink_rejected
};
struct Failure final {
    Error code{};
    num::Failure detail{}; // valid for Error::numeric
};
[[nodiscard]] View reason(Failure) noexcept;

/// Borrowed only for run(). Synchronous provisional output; no prompt or EOS.
struct TokenSinkV1 {
    static constexpr int version=1;
    [[nodiscard]] virtual bool write(Token) noexcept=0;
protected:
    ~TokenSinkV1()=default;
};

struct Options final {
    /// KV plus a conservative bound on numerical working arrays; excludes the S1 and S2 quotas.
    Count bytes=Count{128}<<20;
    num::ReductionV1 reduce=num::ordered;
    /// Only an explicit marker ends the continuation early. The marker is not returned.
    std::optional<Token> stop_id{};
    TokenSinkV1* sink{};
};
struct Reply final {
    std::vector<Token> ids;
    num::Vector logits;
    Count kv_bytes{};
    Count workspace_bound_bytes{};
    bool stopped{};
    Count reused_tokens{},forwarded_tokens{};
    CheckpointWork checkpoints{};
};
using Result=std::expected<Reply,Failure>;

/// Greedy continuation. No implicit BOS or EOS, no shared KV, no CPU/device fallback.
/// KV bytes describe the reservation, even on an early stop.
[[nodiscard]] Result run(const wt::Store&,Prompt,Token steps,Options = {},std::stop_token = {}) noexcept;
} // namespace titan::decoder::v1

#pragma once
#include "titan/dense.hpp"
#include "titan/numeric.hpp"

#include <optional>
#include <string>

namespace titan::qcpu::v1 {
namespace schema=titan::dense::v1;
namespace num=titan::numeric::v1;
namespace wt=titan::weights::v1;
using Word=std::uint32_t;
using Count=std::uint64_t;
using View=std::string_view;
using Prompt=std::span<const Word>;
inline constexpr Word max_steps=256;

enum class Method : std::uint8_t { ordered,fused };
struct Options final {
    Word steps=1;
    Count work_bytes=schema::Request{}.work_bytes,weight_bytes=schema::max_weight;
    Method method=Method::ordered;
    Word projection_workers=1;
};
enum class Error : std::uint8_t {
    cancelled,invalid_prompt,invalid_id,invalid_steps,invalid_method,invalid_projection_workers,
    numeric,layout,arithmetic,allocation_failed,internal_error
};
struct Failure final { Error code; schema::Failure layout{}; num::Failure numeric{}; };
[[nodiscard]] View reason(Failure) noexcept;
/// history counts previous-position attention scores, excluding diagonal scores.
struct Stats final { Count prefill{},decode{},kv_rows{},history{},outputs{}; };
struct Reply final {
    std::vector<Word> ids;
    num::Vector logits; // vocabulary order, last prediction only
    Stats stats;
    schema::Budget budget;
};
using Result=std::expected<Reply,Failure>;
/// Causal dense Qwen2 on CPU. Fixed-count raw predictions, no EOS policy, template or fallback.
[[nodiscard]] Result run(const wt::Store&,Prompt,Options={},std::stop_token = {}) noexcept;
enum class Stop : std::uint8_t { length,eos };
struct TextReply final {
    Reply raw;
    std::string bytes;
    bool stopped{};
};
/// Literal UTF-8 prompt, one vocabulary from the same open Store as the weights.
/// Result bytes can end mid-codepoint. Callers must validate before emitting JSON text.
using TextResult=std::expected<TextReply,View>;
[[nodiscard]] TextResult run_text(const wt::Store&,View,Options={},Stop=Stop::length,
                                  std::stop_token = {}) noexcept;
/// Single explicit ChatML turn. EOS policy recognizes the validated im_end and endoftext IDs.
[[nodiscard]] TextResult run_chat(const wt::Store&,View,std::optional<View> system={},Options={},
                                  Stop=Stop::eos,std::stop_token = {}) noexcept;
} // namespace titan::qcpu::v1

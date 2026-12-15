#pragma once

#include "titan/qwen2.hpp"

namespace titan::qwen2::v1 {
using ChatIds=std::expected<Ids,View>;

/// Encode a single ChatML user turn using the same catalog as the vocabulary.
/// Only the formatter can supply control IDs; both caller spans are literal.
/// No template interpreter, inferred format, tool calls or retained history.
[[nodiscard]] ChatIds encode_chat(const catalog::v1::Catalog&,const Vocabulary&,View prompt,
                                  std::optional<View> system={},std::stop_token = {}) noexcept;
} // namespace titan::qwen2::v1

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <stop_token>
#include <string_view>
#include <vector>

namespace titan::qwen4::v1 {
using Id=std::uint32_t;
using View=std::string_view;
using Ids=std::vector<Id>;
using Spans=std::vector<std::size_t>;
inline constexpr std::size_t max_input=65536,max_ids=65536,max_output=1U<<20;
enum class Error : std::uint8_t {
    cancelled,unsupported_profile,invalid_dictionary,duplicate_piece,invalid_controls,
    invalid_bytes,invalid_merges,dictionary_limit,invalid_utf8,input_limit,output_limit,
    invalid_id,invalid_policy,allocation_failed,internal_error
};
template<class T> using Result=std::expected<T,Error>;
[[nodiscard]] View reason(Error) noexcept;
/// Byte ends of successive Qwen4Exp pre-tokens, with Unicode marks and no normalization.
[[nodiscard]] Result<Spans> boundaries(View,std::stop_token = {}) noexcept;
} // namespace titan::qwen4::v1

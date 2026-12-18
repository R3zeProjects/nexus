#pragma once

#include "titan/catalog.hpp"
#include "nexus_next/text.hpp"

#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>

namespace titan::tokenizer::v1 {
namespace nx=nexus::next::v1;
using Id=nx::Id;
using Ids=nx::TextIds;
using Flags=nx::TextFlags;
using View=std::string_view;
enum class Error : std::uint8_t {
    cancelled, unsupported_profile, invalid_dictionary, duplicate_piece, invalid_controls, invalid_bytes,
    invalid_prompt, invalid_utf8, invalid_id, input_limit, output_limit, context_exceeded, invalid_policy,
    allocation_failed, internal_error
};
template<class T> using Result=std::expected<T,Error>;
[[nodiscard]] View reason(Error) noexcept;
[[nodiscard]] bool utf8_valid(View text) noexcept;
inline constexpr std::size_t max_input=65536;
inline constexpr std::size_t max_ids=262144;
inline constexpr std::size_t max_context=4096;

namespace detail { struct Index; }
class Vocabulary;
using Owner=std::unique_ptr<const Vocabulary>;
[[nodiscard]] Result<Owner> load(const titan::catalog::v1::Catalog&,std::stop_token = {}) noexcept;

/// Owns all strings independently from its source. No chat templates are evaluated.
class Vocabulary final {
    friend Result<Owner> load(const titan::catalog::v1::Catalog&,std::stop_token) noexcept;
    std::unique_ptr<const detail::Index> index_;
    explicit Vocabulary(std::unique_ptr<const detail::Index>) noexcept;
public:
    ~Vocabulary();
    Vocabulary(const Vocabulary&)=delete;
    Vocabulary(Vocabulary&&)=delete;
    Vocabulary& operator=(const Vocabulary&)=delete;
    Vocabulary& operator=(Vocabulary&&)=delete;
    [[nodiscard]] Id size() const noexcept;
    [[nodiscard]] Id bos() const noexcept;
    [[nodiscard]] Id eos() const noexcept;
    [[nodiscard]] static constexpr bool supports_chat() noexcept { return false; }

    /// Low-level encoder: add/parse special tokens only when requested.
    [[nodiscard]] Result<Ids> encode(View,Flags,std::stop_token = {}) const noexcept;
    /// Plain user prompt through the existing versioned TextV1 adapter; not chat.
    [[nodiscard]] Result<Ids> prompt(View,Id room,nx::TextBuffer = nx::TextBuffer::estimate,
                                     std::stop_token = {}) const noexcept;
    /// Returned bytes belong to this Vocabulary and need not be valid UTF-8.
    [[nodiscard]] Result<View> piece(Id,bool show_special=false) const & noexcept;
    Result<View> piece(Id,bool=false) const && =delete;
    /// Concatenated continuation bytes, including any initial space.
    [[nodiscard]] Result<std::string> render(std::span<const Id>,bool show_special=false,
                                              std::stop_token = {}) const noexcept;
};
} // namespace titan::tokenizer::v1

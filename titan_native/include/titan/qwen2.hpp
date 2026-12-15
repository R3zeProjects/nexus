#pragma once
#include "titan/catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace titan::qwen2::v1 {
using Id=std::uint32_t;
using Ids=std::vector<Id>;
using View=std::string_view;
using Spans=std::vector<std::size_t>;
inline constexpr std::size_t max_input=65536, max_ids=65536, max_output=1U<<20;
enum class Error : std::uint8_t {
    cancelled, unsupported_profile, invalid_dictionary, duplicate_piece, invalid_controls,
    invalid_bytes, invalid_merges, dictionary_limit, invalid_utf8, input_limit, output_limit,
    invalid_id, invalid_policy, allocation_failed, internal_error
};
template<class T> using Result=std::expected<T,Error>;
[[nodiscard]] View reason(Error) noexcept;
/// Byte end offsets of successive pre-tokens, before any merges. No implicit NFC.
[[nodiscard]] Result<Spans> boundaries(View text,std::stop_token = {}) noexcept;

enum class Special : std::uint8_t { literal, user, all };
enum class Method : std::uint8_t { heap, ordered };
struct Policy final {
    Special special=Special::user;
    Method method=Method::heap;
};
struct Rule final { Id rank,token; };
namespace detail { struct Index; }
class Vocabulary;
using Owner=std::unique_ptr<const Vocabulary>;
[[nodiscard]] Result<Owner> load(const catalog::v1::Catalog&,std::stop_token = {},
                                 std::pmr::memory_resource* scratch=std::pmr::new_delete_resource()) noexcept;

/// Immutable: no reference to the original catalog, descriptors or input stream.
class Vocabulary final {
    friend Result<Owner> load(const catalog::v1::Catalog&,std::stop_token,
                              std::pmr::memory_resource*) noexcept;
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
    /// Validated ChatML start-of-turn control ID from the same vocabulary.
    [[nodiscard]] Id turn_start() const noexcept;
    /// Diagnostic lookup; no rule is represented by std::nullopt.
    [[nodiscard]] std::optional<Rule> rule(Id left,Id right) const noexcept;
    /// Tokens need not begin or end on a UTF-8 boundary.
    [[nodiscard]] Result<View> piece(Id,bool show_special=false) const & noexcept;
    Result<View> piece(Id,bool=false) const && =delete;
    [[nodiscard]] Result<Ids> encode(View,Policy={},std::stop_token = {}) const noexcept;
    [[nodiscard]] Result<std::string> render(std::span<const Id>,bool show_special=false,
                                             std::stop_token = {}) const noexcept;
};
} // namespace titan::qwen2::v1

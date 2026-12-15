#pragma once

#include "titan/catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <memory_resource>
#include <span>
#include <string>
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

enum class Special : std::uint8_t { literal,all };
/// Vocabulary IDs only. Neither padding nor text_eos assigns generation or PLE state.
struct Controls final { Id padding{},turn_start{},text_eos{},think_start{},think_end{}; };
namespace detail { struct Index; }
class Vocabulary;
using Owner=std::unique_ptr<const Vocabulary>;
/// Admit only the explicit qwen4exp/gpt2/pre=qwen4 vocabulary profile. No tensors read.
[[nodiscard]] Result<Owner> load(const catalog::v1::Catalog&,std::stop_token = {},
                                 std::pmr::memory_resource* scratch=std::pmr::new_delete_resource()) noexcept;

class Vocabulary final {
    friend Result<Owner> load(const catalog::v1::Catalog&,std::stop_token,std::pmr::memory_resource*) noexcept;
    std::unique_ptr<const detail::Index> index_;
    explicit Vocabulary(std::unique_ptr<const detail::Index>) noexcept;
public:
    ~Vocabulary();
    Vocabulary(const Vocabulary&)=delete;
    Vocabulary(Vocabulary&&)=delete;
    Vocabulary& operator=(const Vocabulary&)=delete;
    Vocabulary& operator=(Vocabulary&&)=delete;
    [[nodiscard]] Id size() const noexcept;
    [[nodiscard]] Controls controls() const noexcept;
    /// Individual pieces may contain non-UTF-8 bytes.
    [[nodiscard]] Result<View> piece(Id,bool show_special=false) const & noexcept;
    Result<View> piece(Id,bool=false) const && =delete;
    [[nodiscard]] Result<Ids> encode(View,Special=Special::literal,std::stop_token = {}) const noexcept;
    [[nodiscard]] Result<std::string> render(std::span<const Id>,bool show_special=false,
                                             std::stop_token = {}) const noexcept;
};
} // namespace titan::qwen4::v1

#pragma once
#include "titan/catalog.hpp"

namespace titan::ple::v1 {
using Id=std::uint32_t;
using Count=std::uint64_t;
using Rows=std::array<Id,16>;
enum class Error : std::uint8_t {
    unsupported_profile,invalid_metadata,invalid_table,invalid_range,invalid_history,invalid_id
};
template<class T> using Result=std::expected<T,Error>;
[[nodiscard]] std::string_view reason(Error) noexcept;

/// Addresses only: one PLE layer, two groups of eight heads, Q5_1 rows of width 128.
/// Immutable value; neither borrows a catalog nor opens a weight source.
class Index final {
    Id vocab_{},eos_{};
    std::array<Count,3> multipliers_{};
    Rows offsets_{},sizes_{};
    Index()=default;
public:
    [[nodiscard]] static Result<Index> bind(const catalog::v1::Catalog&) noexcept;
    /// One sequence, up to two predecessors in chronological order. PLE EOS is not chat EOS.
    [[nodiscard]] Result<Rows> rows(Id token,std::span<const Id> previous={}) const noexcept;
};
} // namespace titan::ple::v1

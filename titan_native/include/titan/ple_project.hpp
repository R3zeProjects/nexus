#pragma once
#include "titan/ple_read.hpp"
#include "titan/numeric.hpp"

namespace titan::ple::v1 {
inline constexpr Count projection_bytes=16*96+(8192+2048)*8*176;
/// Only the PLE key/value dot products use this selector. Both sums are ordered binary64.
enum class Arithmetic : std::uint8_t { ordered64, scalar074 };
struct Projection final {
    Rows rows{};
    numeric::v1::Vector key,value; // four contiguous streams of 2048 and one shared vector of 2048
    Count payload_bytes{};
    Arithmetic arithmetic{Arithmetic::ordered64};
};
using ProjectResult=std::expected<Projection,std::string_view>;
/// One ID; validate both matrices and the logical weight limit before reading any tensor.
/// Raw projections only. No hidden state, normalization, gating, convolution or sampling.
[[nodiscard]] ProjectResult project(const weights::v1::Store&,Id token,std::span<const Id> previous={},
                                    Count weight_bytes=projection_bytes,std::stop_token = {}) noexcept;
/// Explicit v0.7.4 scalar compatibility rounds each product to binary32 before summation.
[[nodiscard]] ProjectResult project(Arithmetic,const weights::v1::Store&,Id token,
                                    std::span<const Id> previous={},Count weight_bytes=projection_bytes,
                                    std::stop_token = {}) noexcept;
} // namespace titan::ple::v1

#pragma once
#include "titan/ple_read.hpp"
#include "titan/numeric.hpp"

namespace titan::ple::v1 {
inline constexpr Count projection_bytes=16*96+(8192+2048)*8*176;
struct Projection final {
    Rows rows{};
    numeric::v1::Vector key,value; // four contiguous streams of 2048 and one shared vector of 2048
    Count payload_bytes{};
};
using ProjectResult=std::expected<Projection,std::string_view>;
/// One ID; validate both matrices and the logical weight limit before reading any tensor.
/// Raw projections only. No hidden state, normalization, gating, convolution or sampling.
[[nodiscard]] ProjectResult project(const weights::v1::Store&,Id token,std::span<const Id> previous={},
                                    Count weight_bytes=projection_bytes,std::stop_token = {}) noexcept;
} // namespace titan::ple::v1

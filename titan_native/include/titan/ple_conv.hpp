#pragma once
#include "titan/numeric.hpp"

namespace titan::ple::v1 {
inline constexpr std::size_t conv_streams=4,conv_width=2048,conv_channels=conv_streams*conv_width;
inline constexpr std::size_t conv_taps=4,conv_dilation=3,conv_steps=(conv_taps-1)*conv_dilation;
inline constexpr std::size_t conv_state_values=conv_steps*conv_channels;
inline constexpr std::size_t conv_weight_bytes=conv_channels*conv_taps*4;
struct Convolved final {
    numeric::v1::Vector activated,history; // new vectors; history is oldest-position first
    weights::v1::Count payload_bytes{},windows{};
};
using ConvResult=std::expected<Convolved,std::string_view>;
/// One position, one sequence. history must contain exactly 9*8192 finite floats,
/// oldest position first and in the same stream order as normalized.
/// Supply an explicit all-zero history at the beginning. No implicit state or residual.
[[nodiscard]] ConvResult convolve(const weights::v1::Store&,std::span<const float> normalized,
                                  std::span<const float> history,
                                  weights::v1::Count weight_bytes=conv_weight_bytes,
                                  std::stop_token = {}) noexcept;
} // namespace titan::ple::v1

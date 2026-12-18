#pragma once
#include "titan/ple_project.hpp"

namespace titan::ple::v1 {
inline constexpr Count gate_bytes=projection_bytes+3*8192*4;
struct Gated final {
    Rows rows{};
    std::array<float,4> gates{};
    numeric::v1::Vector gated,normalized; // four contiguous streams each, before convolution
    Count payload_bytes{};
    Arithmetic arithmetic{Arithmetic::ordered64}; // projection products only
};
using GateResult=std::expected<Gated,std::string_view>;
/// One explicit hidden state for the same position, exactly 4*2048 finite floats.
/// All tensors are bound to this store; does not advance recurrent or convolution state.
[[nodiscard]] GateResult gate(const weights::v1::Store&,Id token,std::span<const float> hidden,
                              std::span<const Id> previous={},Arithmetic = Arithmetic::ordered64,
                              Count weight_bytes=gate_bytes,std::stop_token = {}) noexcept;
} // namespace titan::ple::v1

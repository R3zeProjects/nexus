#pragma once
#include "titan/ple_conv.hpp"
#include "titan/ple_gate.hpp"

namespace titan::ple::v1 {
inline constexpr Count step_bytes=gate_bytes+conv_weight_bytes;
struct StepOptions final {
    Arithmetic arithmetic{Arithmetic::ordered64};
    Count weight_bytes{step_bytes};
};
struct Stepped final {
    Rows rows{};
    std::array<float,4> gates{};
    numeric::v1::Vector updated_hidden,conv_history;
    Count payload_bytes{};
    Arithmetic arithmetic{Arithmetic::ordered64}; // projection products only
};
using StepResult=std::expected<Stepped,std::string_view>;
/// One PLE layer and position, not a model forward pass. prior_ids are at most two
/// previous IDs, oldest first; conv_history is nine prior normalized vectors, NOT IDs.
/// hidden is the input from the preceding computation of this position. updated_hidden
/// goes to the next stage of the same position; it is not the next token's hidden.
[[nodiscard]] StepResult step(const weights::v1::Store&,Id token,std::span<const float> hidden,
                              std::span<const Id> prior_ids,std::span<const float> conv_history,
                              StepOptions = {},std::stop_token = {}) noexcept;
} // namespace titan::ple::v1

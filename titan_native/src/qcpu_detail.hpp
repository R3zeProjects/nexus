#pragma once
#include "titan/qcpu.hpp"

#include <optional>

namespace titan::qcpu::v1::detail {
enum class Site : std::uint8_t {
    hidden,normalized,q_pre,k_before_rotation,v,q,k,attention,attention_residual,
    ffn_norm,ffn_gate,ffn_up,block_output
};
struct State final {
    Site site;
    Word layer,position;
    std::span<const float> values;
};
/// Conformance seam only. Spans are borrowed until the callback returns.
/// Production run() never attaches an observer or stores intermediate activations.
class Observer {
public:
    virtual ~Observer()=default;
    virtual void state(State)=0;
    virtual void distribution(Word layer,Word position,Word head,std::span<const double>)=0;
};
[[nodiscard]] Result observe(const wt::Store&,Prompt,Options,std::stop_token,Observer*,
                             std::optional<Word> eos={},std::optional<Word> endoftext={}) noexcept;
} // namespace titan::qcpu::v1::detail

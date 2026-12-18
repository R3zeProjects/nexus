#pragma once
#include "titan/decoder.hpp"

namespace titan::decoder::v1::detail {
// All dimensions are bounded before any product or payload allocation.
struct Widths final { Count model,hidden,vocab,layers,context; };
struct Heads final { Count count,groups,depth,kv; };
struct Shape final {
    Widths axes;
    Heads heads;
    double epsilon,base;
};
struct Plan final {
    Shape shape;
    Count positions,kv_bytes,workspace;
};

inline void ensure(bool condition,Error code) {
    if (!condition) throw Failure{code};
}
inline void checkpoint(std::stop_token stop) {
    ensure(!stop.stop_requested(),Error::cancelled);
}

[[nodiscard]] Plan admit(const wt::Store&,Prompt,Token,Options,std::stop_token);
} // namespace titan::decoder::v1::detail

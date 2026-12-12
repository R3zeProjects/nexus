#pragma once
#include <algorithm>
#include <cstdint>

namespace nxvk {
// The push constants and offsets use the same uint32 word layout as q5-f32.comp.
struct Q5Layout { uint32_t cols, rows, width, activation, row_id, result, decoded; };
static_assert(sizeof(Q5Layout)==7*4 && sizeof(float)==4,"Unexpected F32 layout");

struct Q5Window {
    Q5Layout layout{};
    uint32_t bytes=0;
};

// One reusable buffer: packed Q5_K rows, invariant F32 activations, row
// selectors, F32 outputs and (only for validation) expanded F32 weights.
// Bound every product before narrowing. Capacity is separate from the row
// count used by the last dispatch; its offsets must stay fixed.
inline Q5Window q5_window(uint32_t width, uint32_t max_rows, bool verify, uint64_t limit) {
    if (!width || width>16384 || width%256 || !max_rows) return {};
    constexpr uint32_t cols=3;
    const uint64_t codes=44*(width/256);
    const uint64_t fixed=uint64_t(cols)*width;
    const uint64_t row=codes+1+cols+(verify?width:0);
    const uint64_t words=std::min<uint64_t>(limit,UINT32_MAX)/4;
    if (words<fixed+row) return {};
    uint32_t n=uint32_t(std::min<uint64_t>(max_rows,(words-fixed)/row));
    uint32_t activation=uint32_t(n*codes);
    uint32_t row_id=uint32_t(activation+fixed);
    uint32_t result=row_id+n;
    return {{cols,n,width,activation,row_id,result,result+n*cols},uint32_t(4*(fixed+n*row))};
}
} // namespace nxvk

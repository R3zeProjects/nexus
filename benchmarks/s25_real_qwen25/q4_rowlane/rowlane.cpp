#include "rowlane.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <emmintrin.h>
#include <limits>
#include <new>
#include <xmmintrin.h>

namespace rowlane {
namespace {
namespace q4=num::q4;
using E=num::Error;
using num::Word;
using Bytes=std::span<const std::byte>;
using Values=std::span<const float>;
constexpr Count lanes=4;
static_assert(sizeof(float)==4 && sizeof(double)==8 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<double>::is_iec559);
static_assert(num::max_values*num::max_values*q4::bytes<=std::numeric_limits<Count>::max());

auto rejected(E code) noexcept {return std::unexpected(num::Failure{code});}

struct alignas(16) TileScratch final {
    __m128d lower;
    __m128d upper;
    std::array<float,lanes> scale;
    std::array<double,lanes> sums;
};
static_assert(sizeof(TileScratch)==80);
static_assert(offsetof(TileScratch,scale)%16==0 && offsetof(TileScratch,sums)%16==0);
static_assert(sizeof(TileScratch)<=sizeof(q4::Block));

int nibble(const std::byte* row,std::size_t column) noexcept {
    const int pair=std::to_integer<int>(row[2+column%(q4::values/2)]);
    const int shift=column>=q4::values/2 ? 4 : 0;
    return ((pair>>shift)&15)-8;
}

// Exactly one lane per output row. All rows and all their packed blocks are in
// this already-owned span. Only publish the group after every row is valid.
// A declining tile returns no status: scalar traversal of this same span then
// determines the first error in the original row/column order.
[[gnu::noipa]]
bool try_tile4(Bytes packed,Values x,std::span<float,lanes> out) noexcept {
    const Count row_stride=(x.size()/q4::values)*q4::bytes;
    const auto* row0=packed.data();
    const auto* row1=row0+row_stride;
    const auto* row2=row1+row_stride;
    const auto* row3=row2+row_stride;
    TileScratch scratch{_mm_setzero_pd(),_mm_setzero_pd(),{},{}};
    const auto max64=_mm_set1_pd(std::numeric_limits<double>::max());
    const auto abs_mask=_mm_castsi128_pd(_mm_set_epi32(0x7fff'ffff,-1,0x7fff'ffff,-1));
    for (Count i=0;i<x.size();i+=q4::values) {
        const Count at=(i/q4::values)*q4::bytes;
        // Reuse the stock FP16 decoder including its environment and finite-scale
        // checks for each block. No four unpacked blocks are materialized.
        for (Count r=0;r<lanes;++r) {
            const auto checked=num::decode(1,packed.subspan(r*row_stride+at,2));
            if (!checked) return false;
            scratch.scale[r]=*checked;
        }
        const auto scale=_mm_load_ps(scratch.scale.data());
        for (std::size_t j=0;j<q4::values;++j) {
            const auto codes=_mm_set_epi32(nibble(row3+at,j),nibble(row2+at,j),
                                           nibble(row1+at,j),nibble(row0+at,j));
            // Same binary32 dequantization, including signed zero; only then convert
            // the four weights to binary64. Each sum receives columns in order.
            const auto weight=_mm_mul_ps(_mm_cvtepi32_ps(codes),scale);
            const auto v=_mm_set1_pd(double(x[i+j]));
            scratch.lower=_mm_add_pd(scratch.lower,_mm_mul_pd(v,_mm_cvtps_pd(weight)));
            scratch.upper=_mm_add_pd(scratch.upper,_mm_mul_pd(v,_mm_cvtps_pd(_mm_movehl_ps(weight,weight))));
            if (_mm_movemask_pd(_mm_cmple_pd(_mm_and_pd(scratch.lower,abs_mask),max64))!=3 ||
                _mm_movemask_pd(_mm_cmple_pd(_mm_and_pd(scratch.upper,abs_mask),max64))!=3)
                return false;
        }
    }
    _mm_store_pd(scratch.sums.data(),scratch.lower);
    _mm_store_pd(scratch.sums.data()+2,scratch.upper);
    for (double sum:scratch.sums)
        if (std::abs(sum)>std::numeric_limits<float>::max()) return false;
    for (Count r=0;r<lanes;++r) out[r]=static_cast<float>(scratch.sums[r]);
    return true;
}

template<bool TraceOn>
num::Result<num::Vector> evaluate(const num::wt::Store& store,num::View name,Values x,
    Policy policy,num::Options opt,std::stop_token stop,Trace* trace) noexcept {
    if constexpr (TraceOn) *trace={};
    if (stop.stop_requested()) return rejected(E::cancelled);
    if (!num::environment_ok()) return rejected(E::floating_environment);
    if (!opt.reduce || !opt.limit || opt.limit>num::max_values) return rejected(E::invalid_limits);
    const auto* catalog=store.catalog();
    if (!catalog) return rejected(E::store_closed);
    const auto* tensor=catalog->tensor(name);
    if (!tensor) return rejected(E::unknown_tensor);
    if (tensor->rank!=2) return rejected(E::invalid_rank);
    if (tensor->code!=2) return rejected(E::unsupported_layout);
    if (opt.nibbles!=q4::Method::paired && opt.nibbles!=q4::Method::linear)
        return rejected(E::invalid_limits);
    const Count columns=tensor->extent[0],rows=tensor->extent[1],chunk=store.capacity()/q4::bytes;
    if (!chunk) return rejected(E::window_too_small);
    if (!columns || !rows || columns>opt.limit || rows>opt.limit) return rejected(E::dimension_limit);
    const Count units=columns/q4::values,length=rows*units;
    if (columns!=x.size() || columns%q4::values || length*q4::bytes!=tensor->bytes)
        return rejected(E::invalid_shape);
    for (float val:x)
        if ((std::bit_cast<Word>(val)&0x7f800000U)==0x7f800000U)
            return rejected(E::nonfinite_input);

    // Keep the stock polling cadence for live/cancellable calls. The packed
    // evaluator never calls a client reducer inside a SIMD tile.
    const bool use_lanes=policy.route==Route::rows4 && policy.permit_sse2 && sse2_available() &&
                         opt.reduce==num::ordered && opt.nibbles==q4::Method::paired && !stop.stop_possible();
    if constexpr (TraceOn) trace->lane_eligible=use_lanes;
    try {
        num::Vector y(rows);
        Count column=0,out=0;
        double sum=0;
        for (Count at=0;at<length;) {
            const Count n=std::min(length-at,chunk);
            if constexpr (TraceOn) ++trace->window_requests;
            const auto window=store.read(name,{at*q4::bytes,n*q4::bytes},stop);
            if (!window) {
                if (window.error().code==num::wt::Error::cancelled) return rejected(E::cancelled);
                return std::unexpected(num::Failure{E::storage,window.error()});
            }
            const auto payload=window->bytes();
            Count replay_until=0;
            for (Count i=0;i<n;) {
                if (!(i%1024) && stop.stop_requested()) return rejected(E::cancelled);
                if (use_lanes && i>=replay_until && !column && n-i>=lanes*units) {
                    const unsigned saved=_mm_getcsr();
                    if constexpr (TraceOn) trace->scratch_high=std::max(trace->scratch_high,packed_tile_bytes());
                    const auto group=payload.subspan(i*q4::bytes,lanes*units*q4::bytes);
                    if (try_tile4(group,x,std::span<float,lanes>(y.data()+out,lanes))) {
                        out+=lanes;
                        i+=lanes*units;
                        if constexpr (TraceOn) trace->simd_rows+=lanes;
                        continue;
                    }
                    // Restore SSE sticky flags from any discarded work. The original
                    // FE control state (including an external callback's changes) is
                    // not repaired. The lane scratch has gone out of scope before replay.
                    _mm_setcsr(saved);
                    replay_until=i+lanes*units;
                    if constexpr (TraceOn) ++trace->replayed_tiles;
                }
                if constexpr (TraceOn) {
                    ++trace->scalar_blocks;
                    trace->scratch_high=sizeof(q4::Block);
                }
                const auto block=q4::decode(payload.subspan(i*q4::bytes,q4::bytes),opt.nibbles,stop);
                if (!block) return std::unexpected(block.error());
                for (float val:*block) {
                    sum=opt.reduce(sum,val,x[column]);
                    if (!std::isfinite(sum)) return rejected(E::nonfinite_accumulator);
                    if (++column==columns) {
                        if (std::abs(sum)>std::numeric_limits<float>::max()) return rejected(E::output_overflow);
                        y[out++]=static_cast<float>(sum);
                        sum=0;
                        column=0;
                    }
                }
                ++i;
            }
            at+=n;
        }
        if (stop.stop_requested()) return rejected(E::cancelled);
        return y;
    } catch (const std::bad_alloc&) {
        return rejected(E::allocation_failed);
    } catch (...) {
        return rejected(E::internal_error);
    }
}
} // namespace

Count packed_tile_bytes() noexcept {return sizeof(TileScratch);}
bool sse2_available() noexcept {return __builtin_cpu_supports("sse2")!=0;}
num::Result<num::Vector> matvec(const num::wt::Store& store,num::View name,Values x,
    Policy policy,num::Options opt,std::stop_token stop,Trace* trace) noexcept {
    if (trace) return evaluate<true>(store,name,x,policy,opt,stop,trace);
    return evaluate<false>(store,name,x,policy,opt,stop,nullptr);
}
} // namespace rowlane

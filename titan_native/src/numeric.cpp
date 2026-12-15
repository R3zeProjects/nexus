#include "titan/numeric.hpp"
#include "packed_layout.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <emmintrin.h>
#include <limits>
#include <new>
#include <optional>
#include <xmmintrin.h>

namespace titan::numeric::v1 {
namespace {
using E=Error;
using Bytes=std::span<const std::byte>;
static_assert(sizeof(float)==4 && sizeof(double)==8 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<double>::is_iec559);
static_assert(std::endian::native==std::endian::little); // S0: native x86-64.
static_assert(4*max_values*max_values<=std::numeric_limits<Count>::max());

auto reject(E e) noexcept { return std::unexpected(Failure{e}); }
} // namespace
bool environment_ok() noexcept {
    // Ignore accumulated exception flags; require default masks and no FTZ or DAZ.
    return std::fegetround()==FE_TONEAREST && (_mm_getcsr()&0xffc0U)==0x1f80U;
}
namespace {
constexpr Count width(Word code) noexcept {
    return code==0 ? 4U : (code==1 || code==30 ? 2U : 0U);
}
bool finite_bits(Word bits) noexcept { return (bits&0x7f800000U)!=0x7f800000U; }

/// Input is a complete element with a previously checked code.
Result<float> scalar(Word code,const std::byte* src) noexcept {
    auto byte=[&](int n){ return std::to_integer<Word>(src[n]); };
    Word bits=byte(0)|(byte(1)<<8);
    if (code==0) {
        bits|=(byte(2)<<16)|(byte(3)<<24);
    } else if (code==30) {
        bits<<=16;
    } else {
        const Word sign=(bits&0x8000U)<<16;
        const Word exponent=(bits>>10)&31U;
        Word fraction=bits&1023U;
        if (exponent==31U) return reject(E::nonfinite_weight);
        Word biased=exponent+112U;
        if (exponent==0) {
            if (!fraction) return std::bit_cast<float>(sign);
            biased=113U;
            while ((fraction&1024U)==0) {
                fraction<<=1;
                --biased;
            }
            fraction&=1023U;
        }
        bits=sign|(biased<<23)|(fraction<<13);
    }
    if (!finite_bits(bits)) return reject(E::nonfinite_weight);
    return std::bit_cast<float>(bits);
}

struct Request final {
    View name;
    bool multiply;
    Count row;
    std::span<const float> input;
};
struct Plan final {
    Word code;
    Count size,chunk,cols,rows;
    bool ordered_f32,ordered_k;
};

Result<Plan> plan_for(const wt::Store& store,const Request& req,Options opts) noexcept {
    if (!environment_ok()) return reject(E::floating_environment);
    if (!opts.reduce || !opts.limit || opts.limit>max_values) return reject(E::invalid_limits);
    const auto* catalog=store.catalog();
    if (!catalog) return reject(E::store_closed);
    const auto* tensor=catalog->tensor(req.name);
    if (!tensor) return reject(E::unknown_tensor);
    if (tensor->rank!=2 && (req.multiply || tensor->rank!=1)) return reject(E::invalid_rank);
    const Count k=tensor->extent[0];
    const Count m=tensor->rank==2 ? tensor->extent[1] : 1;
    if (req.row>=m) return reject(E::invalid_row);
    const auto* quant=packed::find(tensor->code);
    if (quant && tensor->rank!=2) return reject(E::unsupported_layout);
    if (quant && !quant->valid(opts)) return reject(E::invalid_limits);
    const Count size=quant ? quant->bytes : width(tensor->code);
    if (!size) return reject(E::unsupported_layout);
    const Count chunk=store.capacity()/size;
    if (!chunk) return reject(E::window_too_small);
    if (!k || !m || k>opts.limit || m>opts.limit) return reject(E::dimension_limit);
    const Count per_unit=quant ? quant->columns() : 1U;
    // Check axis bounds before products. Keep logical columns separate from storage units.
    if ((req.multiply && k!=req.input.size()) || k%per_unit || (k/per_unit)*m*size!=tensor->bytes)
        return reject(E::invalid_shape);
    for (float val:req.input) {
        if (!finite_bits(std::bit_cast<Word>(val))) return reject(E::nonfinite_input);
    }
    const Word code=tensor->code;
    const bool direct=req.multiply && opts.reduce==ordered && catalog->profile().architecture=="llama";
    return Plan{code,size,chunk,k,m,direct && code==0,direct && code>=10 && code<=14};
}

// SIMD lanes are independent rows, not partial sums of one row. The scalar
// loop handles malformed data and overflow in the original row/error order.
std::optional<std::array<float,4>> ordered_head_four(const std::byte* src,
                                                    std::span<const float> x) noexcept {
    const auto stride=x.size()*sizeof(Word);
    const auto* row1=src+stride;
    const auto* row2=row1+stride;
    const auto* row3=row2+stride;
    const auto exponent=_mm_set1_epi32(0x7f800000);
    auto low=_mm_setzero_pd(),high=_mm_setzero_pd();
    for (Count j=0;j<x.size();++j) {
        const Count at=j*sizeof(Word);
        std::int32_t a,b,c,d;
        std::memcpy(&a,src+at,sizeof(a));
        std::memcpy(&b,row1+at,sizeof(b));
        std::memcpy(&c,row2+at,sizeof(c));
        std::memcpy(&d,row3+at,sizeof(d));
        const auto weights=_mm_set_epi32(d,c,b,a);
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_and_si128(weights,exponent),exponent)))
            return {};
        const auto f=_mm_castsi128_ps(weights);
        const auto v=_mm_set1_pd(double(x[j]));
        low=_mm_add_pd(low,_mm_mul_pd(v,_mm_cvtps_pd(f)));
        high=_mm_add_pd(high,_mm_mul_pd(v,_mm_cvtps_pd(_mm_movehl_ps(f,f))));
    }
    std::array<double,4> sums;
    _mm_storeu_pd(sums.data(),low);
    _mm_storeu_pd(sums.data()+2,high);
    for (double sum:sums)
        if (std::abs(sum)>std::numeric_limits<float>::max()) return {};
    return std::array{static_cast<float>(sums[0]),static_cast<float>(sums[1]),
                      static_cast<float>(sums[2]),static_cast<float>(sums[3])};
}

Result<Vector> evaluate(const wt::Store& store,const Request& req,Options opts,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return reject(E::cancelled);
    const auto spec=plan_for(store,req,opts);
    if (!spec) return std::unexpected(spec.error());
    const auto [code,size,chunk,cols,rows,direct,kdot]=*spec;
    // Live/cancellable requests keep the established 1024-element polling cadence.
    const bool head4=direct && !stop.stop_possible() && req.name=="output.weight";
    const auto* quant=packed::find(code);
    const Count units=quant ? cols/quant->columns() : cols;
    const Count length=req.multiply ? rows*units : units;
    const Count base=req.row*units;
    try {
        Vector result(req.multiply ? rows : cols);
        Count column=0, out=0;
        double sum=0;
        auto finish_row=[&]() -> Result<void> {
            if (std::abs(sum)>std::numeric_limits<float>::max()) return reject(E::output_overflow);
            result[out++]=static_cast<float>(sum);
            column=0;
            sum=0;
            return {};
        };
        auto consume=[&](float weight) -> Result<void> {
            if (!req.multiply) {
                result[out++]=weight;
                return {};
            }
            sum=opts.reduce(sum,weight,req.input[column]);
            if (!std::isfinite(sum)) return reject(E::nonfinite_accumulator);
            if (++column==cols) return finish_row();
            return {};
        };
        for (Count at=0;at<length;) {
            const Count n=std::min(length-at,chunk);
            const auto window=store.read(req.name,{(at+base)*size,n*size},stop);
            if (!window) {
                if (window.error().code==wt::Error::cancelled) return reject(E::cancelled);
                return std::unexpected(Failure{E::storage,window.error()});
            }
            const auto payload=window->bytes();
            if (direct) {
                // Preserve column order, including partial rows across windows.
                // Two finite binary32 factors and <=2^20 terms cannot overflow binary64.
                for (Count i=0;i<n;) {
                    if (!(i%1024) && stop.stop_requested()) return reject(E::cancelled);
                    if (head4 && !column && n-i>=4*cols) {
                        if (const auto block=ordered_head_four(payload.data()+i*sizeof(Word),req.input)) {
                            for (float val:*block) result[out++]=val;
                            i+=4*cols;
                            continue;
                        }
                    }
                    const Count count=std::min({n-i,cols-column,1024-i%1024});
                    const auto* src=payload.data()+i*sizeof(Word);
                    const auto* x=req.input.data()+column;
                    for (Count j=0;j<count;++j) {
                        Word bits;
                        std::memcpy(&bits,src+j*sizeof(Word),sizeof(Word));
                        if (!finite_bits(bits)) return reject(E::nonfinite_weight);
                        sum=ordered(sum,std::bit_cast<float>(bits),x[j]);
                    }
                    i+=count;
                    column+=count;
                    if (column==cols) {
                        if (const auto r=finish_row(); !r) return std::unexpected(r.error());
                    }
                }
                at+=n;
                continue;
            }
            for (Count i=0;i<n;++i) {
                if (!(i%1024) && stop.stop_requested()) return reject(E::cancelled);
                if (quant) {
                    const auto unit=payload.subspan(i*size,size);
                    for (Count part=0;part<quant->segments;++part) {
                        const auto block=quant->unpack(unit,part,opts,stop);
                        if (!block) return std::unexpected(block.error());
                        if (kdot) {
                            // K rows contain whole 32-value segments. The existing unpacker
                            // checks the scales first; finite FP16 scales and bounded codes
                            // yield finite F32 values. Keep a single ordered F64 accumulator.
                            const auto* x=req.input.data()+column;
                            for (Count j=0;j<block->size();++j) sum=ordered(sum,(*block)[j],x[j]);
                            column+=block->size();
                            if (column==cols) {
                                if (const auto r=finish_row(); !r) return std::unexpected(r.error());
                            }
                        } else {
                            for (float value:*block)
                                if (const auto r=consume(value); !r) return std::unexpected(r.error());
                        }
                    }
                } else {
                    const auto value=scalar(code,payload.data()+i*size);
                    if (!value) return std::unexpected(value.error());
                    if (const auto r=consume(*value); !r) return std::unexpected(r.error());
                }
            }
            at+=n;
        }
        if (stop.stop_requested()) return reject(E::cancelled);
        return result;
    } catch (const std::bad_alloc&) { return reject(E::allocation_failed); }
      catch (...) { return reject(E::internal_error); }
}
} // namespace

double ordered(double sum,float weight,float x) noexcept { return sum+double(weight)*double(x); }
double fused(double sum,float weight,float x) noexcept { return std::fma(double(weight),double(x),sum); }

Result<float> decode(Word code,Bytes data) noexcept {
    if (!environment_ok()) return reject(E::floating_environment);
    if (!width(code)) return reject(E::unsupported_layout);
    if (width(code)!=data.size()) return reject(E::invalid_width);
    return scalar(code,data.data());
}

Result<Vector> read_row(const wt::Store& s,View name,Count row,Options opts,std::stop_token stop) noexcept {
    return evaluate(s,{name,false,row,{}},opts,stop);
}
Result<Vector> matvec(const wt::Store& s,View name,std::span<const float> x,
                      Options opts,std::stop_token stop) noexcept {
    return evaluate(s,{name,true,0,x},opts,stop);
}
View reason(Failure f) noexcept {
    switch (f.code) {
    case E::cancelled: return "cancelled";
    case E::floating_environment: return "floating_environment";
    case E::invalid_limits: return "invalid_limits";
    case E::invalid_width: return "invalid_width";
    case E::unsupported_layout: return "unsupported_layout";
    case E::store_closed: return "store_closed";
    case E::unknown_tensor: return "unknown_tensor";
    case E::invalid_rank: return "invalid_rank";
    case E::invalid_row: return "invalid_row";
    case E::window_too_small: return "window_too_small";
    case E::dimension_limit: return "dimension_limit";
    case E::invalid_shape: return "invalid_shape";
    case E::storage: return wt::reason(f.storage);
    case E::nonfinite_input: return "nonfinite_input";
    case E::nonfinite_weight: return "nonfinite_weight";
    case E::nonfinite_accumulator: return "nonfinite_accumulator";
    case E::output_overflow: return "output_overflow";
    case E::allocation_failed: return "allocation_failed";
    case E::internal_error: return "internal_error";
    }
    return "internal_error";
}
} // namespace titan::numeric::v1

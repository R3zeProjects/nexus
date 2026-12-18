#pragma once

#include "titan/weights.hpp"

#include <cstdint>
#include <expected>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

namespace titan::numeric::v1 {
namespace wt = titan::weights::v1;
using Count = std::uint64_t;
using Word = std::uint32_t;
using View = std::string_view;
using Vector = std::vector<float>;

enum class Error : std::uint8_t {
    cancelled, floating_environment, invalid_limits, invalid_width, unsupported_layout,
    store_closed, unknown_tensor, invalid_rank, invalid_row, window_too_small, dimension_limit,
    invalid_shape, storage, nonfinite_input, nonfinite_weight, nonfinite_accumulator,
    output_overflow, allocation_failed, internal_error
};
struct Failure final {
    Error code{};
    wt::Failure storage{}; // only meaningful for Error::storage
};
template<class T> using Result = std::expected<T,Failure>;
[[nodiscard]] View reason(Failure) noexcept;
/// Admission check shared with exact answer replay. Never change caller settings.
[[nodiscard]] bool environment_ok() noexcept;

inline constexpr Count max_values=Count{1}<<20;
/// A pure step in increasing column order. May not change the floating environment.
using ReductionV1 = double (*)(double,float,float) noexcept;
[[nodiscard]] double ordered(double sum,float weight,float x) noexcept;
[[nodiscard]] double fused(double sum,float weight,float x) noexcept;
namespace q4 { enum class Method : std::uint8_t { paired, linear }; }
namespace q8 { enum class Method : std::uint8_t { signed_bits, arithmetic }; }
struct Options final {
    Count limit=max_values; // maximum length of either axis, not a byte count
    ReductionV1 reduce=ordered;
    q8::Method blocks=q8::Method::signed_bits;
    q4::Method nibbles=q4::Method::paired;
};

/// One finite GGUF scalar in little-endian byte order.
[[nodiscard]] Result<float> decode(Word code,std::span<const std::byte>) noexcept;
/// Read one row of a matrix or row 0 of a vector.
[[nodiscard]] Result<Vector> read_row(const wt::Store&,View name,Count row,
                                      Options = {},std::stop_token = {}) noexcept;
/// [K,M] in file order, times K input elements, producing M values.
[[nodiscard]] Result<Vector> matvec(const wt::Store&,View name,std::span<const float> input,
                                    Options = {},std::stop_token = {}) noexcept;
} // namespace titan::numeric::v1

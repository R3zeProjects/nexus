#pragma once

#include "titan/q2_k.hpp"
#include "titan/q3_k.hpp"
#include "titan/q4.hpp"
#include "titan/q4_1.hpp"
#include "titan/q4_k.hpp"
#include "titan/q5.hpp"
#include "titan/q5_1.hpp"
#include "titan/q5_k.hpp"
#include "titan/q6_k.hpp"
#include "titan/q8.hpp"

#include <type_traits>

namespace titan::numeric::v1::packed {
using Block=q4::Block;
inline constexpr Count values=q4::values; // logical values in one scratch block
static_assert(std::is_same_v<Block,q2_k::Block> && values*q2_k::segments==q2_k::values);
static_assert(std::is_same_v<Block,q3_k::Block> && values*q3_k::segments==q3_k::values);
static_assert(std::is_same_v<Block,q4_k::Block> && values*q4_k::segments==q4_k::values);
static_assert(std::is_same_v<Block,q5_k::Block> && values*q5_k::segments==q5_k::values);
static_assert(std::is_same_v<Block,q6_k::Block> && values*q6_k::segments==q6_k::values);
static_assert(std::is_same_v<Block,q8::Block> && values==q8::values);
static_assert(std::is_same_v<Block,q4_1::Block> && values==q4_1::values);
static_assert(std::is_same_v<Block,q5::Block> && values==q5::values);
static_assert(std::is_same_v<Block,q5_1::Block> && values==q5_1::values);

/// Compute admission only. Wire geometry for *other* GGUF types is not permission to execute.
using Bytes=std::span<const std::byte>;
struct Layout final {
    Word code;
    Count bytes,segments;
    [[nodiscard]] constexpr Count columns() const noexcept { return segments*values; }
    bool (*valid)(const Options&) noexcept;
    Result<Block> (*unpack)(Bytes,Count,const Options&,std::stop_token) noexcept;
};

[[nodiscard]] constexpr bool valid_nibbles(const Options& o) noexcept {
    return o.nibbles==q4::Method::paired || o.nibbles==q4::Method::linear;
}

inline constexpr Layout formats[]{
    {2,q4::bytes,1,valid_nibbles,
     [](Bytes b,Count,const Options& o,std::stop_token stop) noexcept {
         return q4::decode(b,o.nibbles,stop);
     }},
    {3,q4_1::bytes,1,valid_nibbles,
     [](Bytes b,Count,const Options& o,std::stop_token stop) noexcept {
         return q4_1::decode(b,o.nibbles,stop);
     }},
    {6,q5::bytes,1,valid_nibbles,
     [](Bytes b,Count,const Options& o,std::stop_token stop) noexcept {
         return q5::decode(b,o.nibbles,stop);
     }},
    {7,q5_1::bytes,1,valid_nibbles,
     [](Bytes b,Count,const Options& o,std::stop_token stop) noexcept {
         return q5_1::decode(b,o.nibbles,stop);
     }},
    {8,q8::bytes,1,
     [](const Options& o) noexcept {
         return o.blocks==q8::Method::signed_bits || o.blocks==q8::Method::arithmetic;
     },
     [](Bytes b,Count,const Options& o,std::stop_token stop) noexcept {
         return q8::decode(b,o.blocks,stop);
     }},
    {10,q2_k::bytes,q2_k::segments,valid_nibbles,
     [](Bytes b,Count segment,const Options& o,std::stop_token stop) noexcept {
         return q2_k::decode(b,segment,o.nibbles,stop);
     }},
    {11,q3_k::bytes,q3_k::segments,valid_nibbles,
     [](Bytes b,Count segment,const Options& o,std::stop_token stop) noexcept {
         return q3_k::decode(b,segment,o.nibbles,stop);
     }},
    {12,q4_k::bytes,q4_k::segments,valid_nibbles,
     [](Bytes b,Count segment,const Options& o,std::stop_token stop) noexcept {
         return q4_k::decode(b,segment,o.nibbles,stop);
     }},
    {13,q5_k::bytes,q5_k::segments,valid_nibbles,
     [](Bytes b,Count segment,const Options& o,std::stop_token stop) noexcept {
         return q5_k::decode(b,segment,o.nibbles,stop);
     }},
    {14,q6_k::bytes,q6_k::segments,valid_nibbles,
     [](Bytes b,Count segment,const Options& o,std::stop_token stop) noexcept {
         return q6_k::decode(b,segment,o.nibbles,stop);
     }},
};
[[nodiscard]] constexpr const Layout* find(Word code) noexcept {
    for (const auto& format:formats)
        if (format.code==code) return &format;
    return nullptr;
}
} // namespace titan::numeric::v1::packed

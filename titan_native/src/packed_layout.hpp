#pragma once

#include "titan/q4.hpp"
#include "titan/q4_1.hpp"
#include "titan/q5.hpp"
#include "titan/q5_1.hpp"
#include "titan/q8.hpp"

#include <type_traits>

namespace titan::numeric::v1::packed {
using Block=q4::Block;
inline constexpr Count values=q4::values;
static_assert(std::is_same_v<Block,q8::Block> && values==q8::values);
static_assert(std::is_same_v<Block,q4_1::Block> && values==q4_1::values);
static_assert(std::is_same_v<Block,q5::Block> && values==q5::values);
static_assert(std::is_same_v<Block,q5_1::Block> && values==q5_1::values);

/// Compute admission only. Wire geometry for *other* GGUF types is not permission to execute.
using Bytes=std::span<const std::byte>;
struct Layout final {
    Word code;
    Count bytes;
    bool (*valid)(const Options&) noexcept;
    Result<Block> (*unpack)(Bytes,const Options&,std::stop_token) noexcept;
};

[[nodiscard]] constexpr bool valid_nibbles(const Options& o) noexcept {
    return o.nibbles==q4::Method::paired || o.nibbles==q4::Method::linear;
}

inline constexpr Layout formats[]{
    {2,q4::bytes,valid_nibbles,
     [](Bytes b,const Options& o,std::stop_token stop) noexcept {
         return q4::decode(b,o.nibbles,stop);
     }},
    {3,q4_1::bytes,valid_nibbles,
     [](Bytes b,const Options& o,std::stop_token stop) noexcept {
         return q4_1::decode(b,o.nibbles,stop);
     }},
    {6,q5::bytes,valid_nibbles,
     [](Bytes b,const Options& o,std::stop_token stop) noexcept {
         return q5::decode(b,o.nibbles,stop);
     }},
    {7,q5_1::bytes,valid_nibbles,
     [](Bytes b,const Options& o,std::stop_token stop) noexcept {
         return q5_1::decode(b,o.nibbles,stop);
     }},
    {8,q8::bytes,
     [](const Options& o) noexcept {
         return o.blocks==q8::Method::signed_bits || o.blocks==q8::Method::arithmetic;
     },
     [](Bytes b,const Options& o,std::stop_token stop) noexcept {
         return q8::decode(b,o.blocks,stop);
     }},
};
[[nodiscard]] constexpr const Layout* find(Word code) noexcept {
    for (const auto& format:formats)
        if (format.code==code) return &format;
    return nullptr;
}
} // namespace titan::numeric::v1::packed

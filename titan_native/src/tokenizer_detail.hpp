#pragma once
#include "titan/tokenizer.hpp"

#include <array>
#include <map>
#include <vector>

namespace titan::tokenizer::v1::detail {
inline constexpr View marker="\xe2\x96\x81";
using N=std::size_t;
enum class Type : std::int32_t { normal=1, unknown=2, control=3, byte=6 };
struct Entry final {
    std::string name;
    std::string decoded;
    float score{};
    Type type{};
};
struct Controls final { Id bos,eos,unknown; };
struct Switches final { bool bos,eos,prefix; };
struct Index final {
    std::vector<Entry> entries;
    // Keys refer to immutable strings in entries. Finish sizing the vector before insertion.
    std::map<View,Id,std::less<>> names;
    std::array<Id,256> bytes{};
    Controls control{};
    Switches add{};
};
inline void require(bool ok,Error e) {
    if (!ok) throw e;
}
inline void checkpoint(std::stop_token stop) {
    require(!stop.stop_requested(),Error::cancelled);
}
/// Called only for valid leading bytes after UTF-8 validation.
inline N length(char lead) noexcept {
    const auto c=static_cast<unsigned char>(lead);
    if (c<0x80U) return 1;
    if (c<0xe0U) return 2;
    return c<0xf0U ? 3U : 4U;
}
} // namespace titan::tokenizer::v1::detail

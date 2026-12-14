#pragma once
#include "nexus_next/history.hpp"
#include <cstring>

namespace fixture {
using namespace nexus::next::v1;
using namespace nexus::next::v1::history;
struct Hash {
    static constexpr int version=1;
    static std::uint64_t of(BytesView data) noexcept {
        std::uint64_t h=14695981039346656037ULL;
        for (auto c:data) h=(h^c)*1099511628211ULL;
        return h;
    }
};
template<class T> void put(Image& bytes,T n) {
    const auto at=bytes.size();
    bytes.resize(at+sizeof(T));
    std::memcpy(bytes.data()+at,&n,sizeof(T));
}
inline Image encode(std::size_t n,bool extra=false,bool columns=false,std::size_t suffix=0) {
    Image data;
    const auto word=[&](std::uint32_t v){put(data,v);};
    word(0xaf143cd8U); word(0); word(1); word(static_cast<std::uint32_t>(n));
    for (std::uint32_t i=0;i<n;++i) {
        word(i); word(1);
        if (extra) {word(i+7);word(i+9);word(1000+i);}
        word(0);
    }
    word(columns?1U:0U); word(2); word(42); word(53);
    for (unsigned side=0;side<2;++side) for (unsigned layer=0;layer<2;++layer) {
        const auto stride=2U+layer;
        const bool tiled=columns && side;
        const auto rows=tiled?3U:1U;
        word(1);
        if (tiled) {word(stride);word(rows);}
        else put(data,std::uint64_t(stride));
        for (unsigned row=0;row<rows;++row) for (std::size_t i=0;i<n*stride;++i)
            data.emplace_back(static_cast<std::uint8_t>(i*31+layer*11+row+17*side));
    }
    for (std::size_t i=0;i<suffix;++i) data.emplace_back(static_cast<std::uint8_t>(n+17*i));
    data.shrink_to_fit();
    return data;
}
using A=Archive<ScalarPrefix,Hash>;
using B=Archive<BlockPrefix,Hash>;
constexpr std::size_t ample=1U<<20;
} // namespace fixture

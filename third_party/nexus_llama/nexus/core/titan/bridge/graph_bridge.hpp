#pragma once
#include "nexus_next/transport.hpp"
namespace nexus::next::bridge {
inline constexpr std::int32_t cpu_argmax_tag=0x4e585431;
#ifdef NEXT_BITS
using GraphRule=::nexus::next::v1::decode::Longest;
#else
using GraphRule=::nexus::next::v1::decode::Recent;
#endif
inline std::int32_t graph_top_one(const float* row,std::int64_t width) noexcept {
    return ::nexus::next::v1::transport::top_one<GraphRule>(row,width);
}
}

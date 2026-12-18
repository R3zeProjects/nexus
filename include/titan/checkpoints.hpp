#pragma once
#include <cstdint>

namespace titan::decoder::v1 {
/// Additional independent cap: fixed journal index plus full ID and F32 K/V copies.
struct Checkpoints final {
    std::uint64_t bytes=std::uint64_t{8}<<20;
    std::uint64_t slots=3;
    std::uint64_t stride=128;
    bool decode=false;
};
/// Atomic observation. Bytes count payload only. No address can escape the owner.
struct CheckpointState final {
    std::uint32_t bytes{};
    std::uint16_t count{},latest{};
    bool operator==(const CheckpointState&) const = default;
};
struct CheckpointWork final {
    std::uint32_t captured{},skipped{};
    bool restored{};
};
} // namespace titan::decoder::v1

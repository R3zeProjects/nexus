#pragma once
#include <cstdint>

namespace titan::decoder::v1 {
/// Logical bytes include one ID and both F32 K/V arrays for each position.
/// No serialized image, reconstruction buffer or pointer leaves the owner.
struct Verification final {
    std::uint64_t verified{},verified_bytes{},latest_bytes{},increment_bytes{};
    bool operator==(const Verification&) const = default;
};
} // namespace titan::decoder::v1

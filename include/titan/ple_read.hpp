#pragma once
#include "titan/ple.hpp"
#include "titan/weights.hpp"

namespace titan::ple::v1 {
struct Embedding final {
    Rows rows{};
    std::array<float,16*128> values{}; // head-major, left to right within each Q5_1 row
    Count payload_bytes{},windows{};
};
using ReadResult=std::expected<Embedding,std::string_view>;
/// Rebind to this Store for every request. Never accept addresses from a different catalog.
/// The result owns all data; no partial embedding is returned on cancellation or failure.
[[nodiscard]] ReadResult read(const weights::v1::Store&,Id token,std::span<const Id> previous={},
                              std::stop_token = {}) noexcept;
} // namespace titan::ple::v1

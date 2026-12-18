#pragma once
#include "titan/ple_conv.hpp"

namespace titan::ple::v1::detail {
/// Validate the scoped descriptor and quotas without requesting any tensor payload.
[[nodiscard]] std::expected<weights::v1::Count,std::string_view>
convolution_chunk(const weights::v1::Store&,weights::v1::Count weight_bytes) noexcept;
} // namespace titan::ple::v1::detail

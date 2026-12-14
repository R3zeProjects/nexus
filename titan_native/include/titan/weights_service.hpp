#pragma once
#include <cstdint>
#include <optional>
#include <streambuf>
#include <string_view>

namespace titan::weights::v1 {
[[nodiscard]] std::optional<std::uint64_t> window_arg(std::string_view arg) noexcept;
[[nodiscard]] int once(std::streambuf& out, std::string_view path, std::uint64_t size);
} // namespace titan::weights::v1

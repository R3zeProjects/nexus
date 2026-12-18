#pragma once
#include <streambuf>
#include <string_view>

namespace titan::decoder::v1 {
[[nodiscard]] int once(std::streambuf& out,std::string_view path,
                       std::string_view ids,std::string_view steps);
} // namespace titan::decoder::v1

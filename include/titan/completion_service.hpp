#pragma once
#include <cstdio>
#include <streambuf>
#include <string_view>

namespace titan::completion::v1 {
/// Exactly one plain UTF-8 prompt, terminated by EOF.
[[nodiscard]] int once(std::FILE* in,std::streambuf& out,std::string_view path,std::string_view steps);
} // namespace titan::completion::v1

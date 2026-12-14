#pragma once
#include <streambuf>
#include <string_view>

namespace titan::catalog::v1 {
/// One immutable inspection of a caller-supplied path. Emits one JSON line.
[[nodiscard]] int once(std::streambuf& out, std::string_view path);
/// Use one fixed path for the lifetime of this service. Each request opens it anew.
void serve(std::streambuf& input, std::streambuf& out, std::string_view path);
} // namespace titan::catalog::v1

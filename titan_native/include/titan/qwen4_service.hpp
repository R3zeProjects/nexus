#pragma once

#include "titan/qwen4.hpp"

#include <cstdio>
#include <streambuf>

namespace titan::qwen4::v1 {
struct Mode final { bool render{},show{};Special special=Special::literal; };
/// One explicit vocabulary operation. No model execution and no legacy fallback.
[[nodiscard]] int once(std::FILE*,std::streambuf&,View path,Mode);
} // namespace titan::qwen4::v1

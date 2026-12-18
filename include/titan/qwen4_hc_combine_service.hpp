#pragma once

#include <cstdio>
#include <streambuf>

namespace titan::qwen4::hc::v1 {
int combine_once(std::FILE* in, std::streambuf& out, int argc, char** argv);
} // namespace titan::qwen4::hc::v1

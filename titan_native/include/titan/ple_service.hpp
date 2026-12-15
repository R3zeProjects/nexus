#pragma once
#include <streambuf>

namespace titan::ple::v1 {
/// One bounded address request. Never reads a tensor payload or emits generated text.
[[nodiscard]] int once(std::streambuf& out,int argc,char** argv);
} // namespace titan::ple::v1

#pragma once
#include <streambuf>

namespace titan::ple::v1 {
/// One bounded address request. Never reads a tensor payload or emits generated text.
[[nodiscard]] int once(std::streambuf& out,int argc,char** argv);
/// One token, Q5_1 only; requires a complete file and does not accept a header prefix.
[[nodiscard]] int read_once(std::streambuf& out,int argc,char** argv);
/// One raw projected key and shared value. No generated text or state.
[[nodiscard]] int project_once(std::streambuf& out,int argc,char** argv);
} // namespace titan::ple::v1

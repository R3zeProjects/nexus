#pragma once
#include <cstdio>
#include <streambuf>

namespace titan::qcpu::v1 {
/// One explicit CPU call. Caller requests raw IDs and optionally the last score vector.
[[nodiscard]] int once(std::streambuf& out,int argc,char** argv);
[[nodiscard]] int once_text(std::FILE*,std::streambuf& out,int argc,char** argv);
[[nodiscard]] int once_chat(std::FILE*,std::streambuf& out,int argc,char** argv);
} // namespace titan::qcpu::v1

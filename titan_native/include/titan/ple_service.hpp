#pragma once
#include <cstdio>
#include <streambuf>

namespace titan::ple::v1 {
/// One bounded address request. Never reads a tensor payload or emits generated text.
[[nodiscard]] int once(std::streambuf& out,int argc,char** argv);
/// One token, Q5_1 only; requires a complete file and does not accept a header prefix.
[[nodiscard]] int read_once(std::streambuf& out,int argc,char** argv);
/// One raw projected key and shared value. No generated text or state.
[[nodiscard]] int project_once(std::streambuf& out,int argc,char** argv);
/// One explicit 4x2048 little-endian float32 hidden state, with EOF immediately after it.
[[nodiscard]] int gate_once(std::FILE*,std::streambuf& out,int argc,char** argv);
/// One normalized position optionally preceded by nine history positions, then EOF.
[[nodiscard]] int conv_once(std::FILE*,std::streambuf& out,int argc,char** argv);
/// One complete PLE step with explicit hidden, previous IDs and optional explicit conv-state bytes.
[[nodiscard]] int step_once(std::FILE*,std::streambuf& out,int argc,char** argv);
} // namespace titan::ple::v1

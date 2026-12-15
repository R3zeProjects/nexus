#pragma once
#include <streambuf>

namespace titan::dense::v1 {
/// One explicit diagnostic operation, never a generation route.
[[nodiscard]] int layout(std::streambuf& out,int argc,char** argv);
} // namespace titan::dense::v1

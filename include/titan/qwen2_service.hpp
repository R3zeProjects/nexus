#pragma once
#include "titan/qwen2.hpp"
#include <cstdio>
#include <streambuf>

namespace titan::qwen2::v1 {
struct Mode final {
    bool render=false;
    bool show=false;
    Special special=Special::user;
};
int once(std::FILE*,std::streambuf&,View file,Mode);
} // namespace titan::qwen2::v1

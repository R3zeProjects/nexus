#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>
namespace acsoe {
using Token = std::int32_t;
struct Generation { std::string text; bool hit_limit{}; };
class Model {
public:
    virtual ~Model() = default;
    virtual std::vector<Token> tokenize(std::string_view prompt) = 0;
    virtual Generation generate(std::span<const Token> prompt, std::size_t max_new_tokens) = 0;
};
}

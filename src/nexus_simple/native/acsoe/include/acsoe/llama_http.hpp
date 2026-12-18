#pragma once
#include "acsoe/model.hpp"
namespace acsoe {
// Single local llama-server instance, raw completion API, no remote hosts.
class LlamaHttp final : public Model {
public:
    explicit LlamaHttp(std::uint16_t port = 8080, long timeout_seconds = 180);
    std::vector<Token> tokenize(std::string_view prompt) override;
    Generation generate(std::span<const Token> prompt, std::size_t max_new_tokens) override;
private:
    std::string base_;
    long timeout_;
};
}

#pragma once
#include "acsoe/model.hpp"
#include <filesystem>
#include <memory>
#include <vector>
namespace acsoe {
struct NativeConfig {
    std::size_t page_tokens = 128;
    std::size_t cache_pages = 8; // immutable full pages in RAM, across all layers
    std::size_t max_context = 0; // 0 = trained limit
    bool allow_rope_extrapolation = false;
};
struct NativeInfo {
    std::size_t layers{}, embedding{}, heads{}, kv_heads{}, head_dim{}, vocab{}, trained_context{};
};
struct NativeStats {
    std::uint64_t tokens{}, kv_bytes{}, kv_read_bytes{}, kv_write_bytes{}, cache_hits{}, cache_misses{}, peak_page_bytes{};
};
// CPU reference implementation: dense causal llama transformer, GGUF v3.
// A session owns its model and mutable disk-backed KV. Single-threaded API.
// Work/checkpoint directories must not exist at entry; never silently overwrite.
class NativeSession final {
public:
    NativeSession(const std::filesystem::path& gguf, const std::filesystem::path& work,
                  NativeConfig cfg = {}, const std::filesystem::path& restore = {});
    ~NativeSession();
    NativeSession(const NativeSession&) = delete;
    NativeSession& operator=(const NativeSession&) = delete;
    NativeSession(NativeSession&&) noexcept;
    NativeSession& operator=(NativeSession&&) noexcept;
    [[nodiscard]] NativeInfo info() const;
    [[nodiscard]] NativeStats stats() const;
    [[nodiscard]] std::span<const float> logits() const;
    [[nodiscard]] bool is_eos(Token token) const;
    // Restricted SentencePiece BPE tokenizer; other tokenizers require token IDs.
    [[nodiscard]] std::vector<Token> tokenize_spm(std::string_view text, bool bos = true) const;
    [[nodiscard]] std::string piece(Token token) const;
    void append(Token token);
    void append(std::span<const Token> tokens);
    [[nodiscard]] std::vector<Token> greedy(std::size_t max_new);
    void checkpoint(const std::filesystem::path& destination);
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
}

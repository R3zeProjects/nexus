#pragma once
#include "acsoe/archive.hpp"
#include "acsoe/model.hpp"
namespace acsoe {
enum class Mode { scan_all, selected };
struct Config {
    std::size_t context_tokens = 4096;
    std::size_t note_tokens = 512;
    std::size_t answer_tokens = 512;
    std::size_t max_calls = 1024;
    std::size_t max_revisits = 3;
    std::size_t selected_chunks = 8;
    Mode mode = Mode::scan_all;
};
struct Statistics {
    std::size_t corpus_chunks{}, reviewed_chunks{}, model_calls{}, revisits{}, limited_notes{}, peak_reserved_tokens{}, original_evidence_chunks{};
    std::uintmax_t corpus_bytes{}, reviewed_bytes{};
    bool answer_hit_limit{};
};
struct Result {
    std::string answer;
    fs::path journal;
    Statistics stats;
    bool all_chunks_reviewed{}; // Coverage, not proof of semantic correctness.
    std::vector<ChunkId> final_evidence;
};
class Engine final {
public:
    Engine(Archive& archive, Model& model, Config config = {});
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) = delete;
    Engine& operator=(Engine&&) = delete;
    ~Engine() = default;
    [[nodiscard]] Result ask(std::string_view question);
private:
    Archive& archive_;
    Model& model_;
    Config config_;
};
}

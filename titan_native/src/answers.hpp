#pragma once
#include "titan/answer_options.hpp"

#include <array>
#include <atomic>
#include <cstdlib>

namespace titan::completion::v1::detail {
[[nodiscard]] Count monotonic_ms() noexcept;
[[nodiscard]] bool compare_block(cpu::Prompt,const std::byte*) noexcept;
[[nodiscard]] bool compare_ids(cpu::Prompt,const std::byte*) noexcept;

/// The injected allocator must obey realloc/free semantics, including failure.
struct AnswerPolicy final {
    static constexpr int version=1;
    decltype(&compare_block) same=compare_block;
    decltype(&monotonic_ms) now=monotonic_ms;
    void* (*grow)(void*,std::size_t) noexcept=std::realloc;
};

/// Private to one Prepared, one immutable configuration and one generation.
/// One writer. Only retained() is concurrently observable.
class Answers final {
    struct Record final {
        Count born;
        Token offset,input,limit,output,chars;
        bool stopped;
        [[nodiscard]] Count bytes() const noexcept { return (input+output)*sizeof(Token)+chars; }
    };
    struct Published final {
        std::atomic<Count> seq{},size{},used{},capacity{};
    } sample_;
    const AnswerPolicy policy_;
    const Count budget_,ttl_;
    std::array<Record,128> index_{}; // most recent first
    std::array<char,256> space_{};
    std::size_t size_{},length_{};
    std::byte* arena_{};
    Count used_{},capacity_{};
    void remove(std::size_t) noexcept;
    void expire(Count now) noexcept;
public:
    static constexpr int version=1;
    explicit Answers(AnswerOptions,AnswerPolicy = {});
    ~Answers();
    Answers(const Answers&)=delete;
    Answers(Answers&&)=delete;
    Answers& operator=(const Answers&)=delete;
    Answers& operator=(Answers&&)=delete;
    [[nodiscard]] static Count cost(Count input,Count output,Count chars) noexcept;
    [[nodiscard]] static bool valid_space(View) noexcept;
    /// Caller validates space before this operation.
    [[nodiscard]] bool activate(View) noexcept;
    /// Caller passes a validated immutable token vector and its exact decoding limit.
    [[nodiscard]] std::optional<Reply> get(cpu::Prompt,Token limit);
    /// Only after get() missed and the output was validated; inputs never alias this arena.
    [[nodiscard]] Disposition put(cpu::Prompt,Token limit,const Reply&) noexcept;
    void publish() noexcept;
    [[nodiscard]] AnswerState retained() const noexcept;
    void clear() noexcept;
};
} // namespace titan::completion::v1::detail

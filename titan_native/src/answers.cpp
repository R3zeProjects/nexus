#include "answers.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <utility>

namespace titan::completion::v1::detail {
namespace {
using Mark=Disposition;
static_assert(sizeof(Token)==4);
Count allowance(AnswerOptions cfg,AnswerPolicy policy) {
    if (!cfg.bytes || cfg.bytes>cpu::max_budget || cfg.ttl_ms>86400000 ||
        !policy.same || !policy.now || !policy.grow || (cfg.delta && !cfg.journal))
        throw cpu::Failure{cpu::Error::invalid_limits};
    if (cfg.bytes<sizeof(Answers)) throw cpu::Failure{cpu::Error::budget_exhausted};
    return cfg.bytes-sizeof(Answers);
}
} // namespace
Count monotonic_ms() noexcept {
    using namespace std::chrono;
    return static_cast<Count>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}
bool compare_block(cpu::Prompt input,const std::byte* stored) noexcept {
    return std::memcmp(input.data(),stored,input.size_bytes())==0;
}
bool compare_ids(cpu::Prompt input,const std::byte* stored) noexcept {
    for (Token id:input) {
        Token value;
        std::memcpy(&value,stored,sizeof(value));
        if (id!=value) return false;
        stored+=sizeof(value);
    }
    return true;
}
Answers::Answers(AnswerOptions config,AnswerPolicy policy)
    : policy_(policy),budget_(allowance(config,policy)),ttl_(config.ttl_ms) {}
Answers::~Answers() { std::free(arena_); }
Count Answers::cost(Count input,Count output,Count chars) noexcept {
    if (!input || input>cpu::max_context || !output || output>cpu::max_steps) return 0;
    const Count ids=(input+output)*sizeof(Token);
    return chars>cpu::max_budget-ids ? 0 : ids+chars;
}
bool Answers::valid_space(View name) noexcept {
    return name.size()<=256 && name.find('\0')==View::npos && tok::utf8_valid(name);
}
bool Answers::activate(View name) noexcept {
    if (name==View(space_.data(),length_)) return false;
    clear();
    std::copy(name.begin(),name.end(),space_.begin());
    length_=name.size();
    return true;
}
void Answers::clear() noexcept {
    std::free(std::exchange(arena_,nullptr));
    used_=capacity_=size_=length_=0;
    space_.fill(0);
    publish();
}
void Answers::publish() noexcept {
    // A reader must never see a new payload count with an old capacity.
    ++sample_.seq;
    sample_.size=size_;
    sample_.used=used_;
    sample_.capacity=capacity_;
    ++sample_.seq;
}
AnswerState Answers::retained() const noexcept {
    for (;;) {
        const Count before=sample_.seq.load();
        if (before%2) continue;
        const AnswerState current{sample_.size.load(),sample_.used.load(),sample_.capacity.load()};
        if (before==sample_.seq.load()) return current;
    }
}
void Answers::remove(std::size_t at) noexcept {
    const auto old=index_[at];
    const auto after=old.offset+old.bytes();
    if (after<used_) std::memmove(arena_+old.offset,arena_+after,used_-after);
    used_-=old.bytes();
    --size_;
    for (std::size_t i=0;i<size_;++i) {
        if (i>=at) index_[i]=index_[i+1];
        if (index_[i].offset>old.offset) index_[i].offset-=static_cast<Token>(old.bytes());
    }
}
void Answers::expire(Count now) noexcept {
    if (!ttl_) return;
    for (auto i=size_;i>0;--i) {
        const auto born=index_[i-1].born;
        if (now<born || now-born>=ttl_) remove(i-1);
    }
}
std::optional<Reply> Answers::get(cpu::Prompt input,Token limit) {
    expire(policy_.now());
    for (std::size_t i=0;i<size_;++i) {
        const auto item=index_[i];
        if (limit!=item.limit || input.size()!=item.input ||
            !policy_.same(input,arena_+item.offset)) continue;
        // Token arrays need not be aligned. Never reinterpret their storage as Token*.
        const auto* data=arena_+item.offset+input.size_bytes();
        Reply copy;
        copy.input_tokens=item.input;
        copy.stopped=item.stopped;
        copy.ids.resize(item.output);
        const auto bytes=item.output*sizeof(Token);
        std::memcpy(copy.ids.data(),data,bytes);
        copy.output.assign(reinterpret_cast<const char*>(data+bytes),item.chars);
        copy.answer_state=Mark::hit;
        for (;i>0;--i) index_[i]=index_[i-1];
        index_.front()=item;
        return copy;
    }
    return {};
}
Disposition Answers::put(cpu::Prompt input,Token limit,const Reply& answer) noexcept {
    if (answer.ids.empty()) return Mark::empty;
    const auto bytes=cost(input.size(),answer.ids.size(),answer.output.size());
    if (!bytes || bytes>budget_) return Mark::no_space;
    const Count now=policy_.now();
    expire(now);
    auto keep=size_;
    auto retained_bytes=used_;
    while (keep>=index_.size() || retained_bytes>budget_-bytes)
        retained_bytes-=index_[--keep].bytes();
    const auto needed=retained_bytes+bytes;
    if (needed>capacity_) {
        // This is the only fallible part. No valid entry is evicted before it succeeds.
        auto* next=policy_.grow(arena_,needed);
        if (!next) return Mark::no_memory;
        arena_=static_cast<std::byte*>(next);
        capacity_=needed;
    }
    while (size_>keep) remove(size_-1);
    auto* at=arena_+used_;
    std::memcpy(at,input.data(),input.size_bytes());
    at+=input.size_bytes();
    const auto tokens=answer.ids.size()*sizeof(Token);
    std::memcpy(at,answer.ids.data(),tokens);
    if (!answer.output.empty()) std::memcpy(at+tokens,answer.output.data(),answer.output.size());
    for (auto i=size_;i>0;--i) index_[i]=index_[i-1];
    index_.front()={now,static_cast<Token>(used_),static_cast<Token>(input.size()),limit,
                    static_cast<Token>(answer.ids.size()),static_cast<Token>(answer.output.size()),answer.stopped};
    ++size_;
    used_=needed;
    return Mark::stored;
}
} // namespace titan::completion::v1::detail

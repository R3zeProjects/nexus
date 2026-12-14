#pragma once
#include "titan/answer_options.hpp"
#include "titan/verification.hpp"

#include <atomic>
#include <memory>
#include <optional>

namespace titan::decoder::v1::detail { class Prefix; class Journal; class Delta; }

namespace titan::completion::v1 {
namespace detail { class Answers; }
enum class Phase : std::uint8_t { idle, running, retired };
enum class PrefixMode : std::uint8_t { linear, blocked };
struct PrefixState final {
    Count tokens{},bytes{},index{},budget{};
};
struct Snapshot final {
    Phase phase;
    Count vocabulary,context;
    cpu::wt::Stats payload;
    PrefixState prefix{};
    cpu::CheckpointState checkpoints{};
    Count checkpoint_index{};
    AnswerState answers{};
    Count answer_index{};
};
/// Borrowed only while turn() owns the phase. No system text is saved across calls.
struct Turn final {
    View prompt;
    bool chat=false;
    std::optional<View> system{},reasoning_effort{};
};
struct Continuation final {
    ByteSinkV1* sink{};
    bool reuse=true,restore_only=false;
    View space{};
    bool cache=true;
};

class Prepared;
using Owner=std::unique_ptr<Prepared>;
using Open=std::expected<Owner,Failure>;

/// Consumes the store even on failure. A successful call includes one real BOS forward pass.
[[nodiscard]] Open prepare(cpu::wt::Store,Options = {},std::stop_token = {}) noexcept;
/// Explicit opt-in, one trusted caller and one immutable model. The budget
/// includes the prefix index in addition to KV and numerical scratch.
[[nodiscard]] Open prepare_prefix(cpu::wt::Store,PrefixMode,Options = {},std::stop_token = {}) noexcept;
/// Explicit second, independent budget. Snapshots never leave this owner.
[[nodiscard]] Open prepare_checkpoints(cpu::wt::Store,PrefixMode,cpu::Checkpoints,
                                       Options = {},std::stop_token = {}) noexcept;
/// Independent v5 alternative. The same limits apply to the compact representation.
[[nodiscard]] Open prepare_delta(cpu::wt::Store,PrefixMode,cpu::Checkpoints,
                                 Options = {},std::stop_token = {}) noexcept;
/// v6 only. Exact answers and any checkpoints have independent byte limits.
[[nodiscard]] Open prepare_answers(cpu::wt::Store,PrefixMode,AnswerOptions,
                                   Options = {},std::stop_token = {}) noexcept;

/// One file and one immutable vocabulary. No external KV. The owner
/// must join all callers before destruction. A concurrent second request fails busy.
class Prepared final {
    friend Open prepare(cpu::wt::Store,Options,std::stop_token) noexcept;
    friend Open prepare_prefix(cpu::wt::Store,PrefixMode,Options,std::stop_token) noexcept;
    friend Open prepare_checkpoints(cpu::wt::Store,PrefixMode,cpu::Checkpoints,
                                    Options,std::stop_token) noexcept;
    friend Open prepare_delta(cpu::wt::Store,PrefixMode,cpu::Checkpoints,
                              Options,std::stop_token) noexcept;
    friend Open prepare_answers(cpu::wt::Store,PrefixMode,AnswerOptions,
                                Options,std::stop_token) noexcept;
    cpu::wt::Store store_;
    tok::Owner vocabulary_;
    Options options_;
    std::atomic<Phase> phase_{Phase::idle};
    struct Memory final {
        std::unique_ptr<cpu::detail::Prefix> prefix{};
        std::unique_ptr<cpu::detail::Journal> journal{};
        std::unique_ptr<cpu::detail::Delta> delta{};
        std::unique_ptr<detail::Answers> answers{};
        void drop_positions() noexcept;
        void clear() noexcept;
        ~Memory();
    } memory_;
    Prepared(cpu::wt::Store,tok::Owner,Options) noexcept;
    [[nodiscard]] Result respond(Turn,Token,Continuation,std::stop_token) noexcept;
public:
    ~Prepared();
    Prepared(const Prepared&)=delete;
    Prepared(Prepared&&)=delete;
    Prepared& operator=(const Prepared&)=delete;
    Prepared& operator=(Prepared&&)=delete;

    [[nodiscard]] Result answer(View,Token,std::stop_token = {}) noexcept;
    /// The sink and owner must outlive the call. Only a successful reply commits output.
    [[nodiscard]] Result stream(View,Token,ByteSinkV1&,std::stop_token = {}) noexcept;
    /// Checkpoint or answer owners. Only prepare_answers enables full replay.
    [[nodiscard]] Result continue_from(View,Token,Continuation,std::stop_token = {}) noexcept;
    /// Explicit text/chat selection, with the same ownership and recovery rules.
    [[nodiscard]] Result turn(Turn,Token,Continuation = {},std::stop_token = {}) noexcept;
    /// Immutable metadata. Missing or unsupported templates never disable plain text.
    [[nodiscard]] titan::chat::v1::Plan chat_profile() const noexcept;
    /// Instantaneous observations; samples are not a reservation or a health check.
    [[nodiscard]] Snapshot snapshot() const noexcept;
    /// Verify every retained cut. A successful audit does not change either tape.
    [[nodiscard]] std::expected<cpu::Verification,Failure> audit_snapshots(std::stop_token = {}) noexcept;
    /// Forget retained rows and answers. Does not close the file or preempt a generation.
    [[nodiscard]] std::expected<void,Failure> forget() noexcept;
};
} // namespace titan::completion::v1

#pragma once
#include "titan/completion.hpp"

#include <atomic>
#include <memory>

namespace titan::completion::v1 {
enum class Phase : std::uint8_t { idle, running, retired };
struct Snapshot final {
    Phase phase;
    Count vocabulary,context;
    cpu::wt::Stats payload;
};

class Prepared;
using Owner=std::unique_ptr<Prepared>;
using Open=std::expected<Owner,Failure>;

/// Consumes the store even on failure. A successful call includes one real BOS forward pass.
[[nodiscard]] Open prepare(cpu::wt::Store,Options = {},std::stop_token = {}) noexcept;

/// One file and one immutable vocabulary. KV never escapes an answer. The owner
/// must join all callers before destruction. A concurrent second request fails busy.
class Prepared final {
    friend Open prepare(cpu::wt::Store,Options,std::stop_token) noexcept;
    cpu::wt::Store store_;
    tok::Owner vocabulary_;
    Options options_;
    std::atomic<Phase> phase_{Phase::idle};
    Prepared(cpu::wt::Store,tok::Owner,Options) noexcept;
    [[nodiscard]] Result respond(View,Token,ByteSinkV1*,std::stop_token) noexcept;
public:
    ~Prepared()=default;
    Prepared(const Prepared&)=delete;
    Prepared(Prepared&&)=delete;
    Prepared& operator=(const Prepared&)=delete;
    Prepared& operator=(Prepared&&)=delete;

    [[nodiscard]] Result answer(View,Token,std::stop_token = {}) noexcept;
    /// The sink and owner must outlive the call. Only a successful reply commits output.
    [[nodiscard]] Result stream(View,Token,ByteSinkV1&,std::stop_token = {}) noexcept;
    /// Instantaneous observations; samples are not a reservation or a health check.
    [[nodiscard]] Snapshot snapshot() const noexcept;
};
} // namespace titan::completion::v1

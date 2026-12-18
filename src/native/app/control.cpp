#include "titan/control.hpp"

#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

namespace titan::control::v1 {
using Op = session::Operation;

std::expected<Counters, Failure> advance(Op op, Counters state) noexcept {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    switch (op) {
    case Op::status:
        if (state.statuses == max) return std::unexpected(Failure::counter_exhausted);
        ++state.statuses;
        return state;
    case Op::reset:
        if (state.epoch == max) return std::unexpected(Failure::counter_exhausted);
        return Counters{state.epoch + 1U, 0};
    case Op::generate:
    case Op::audit:
        return std::unexpected(Failure::not_implemented);
    default:
        return std::unexpected(Failure::invalid_operation);
    }
}

namespace {
using View = std::string_view;
constexpr View traits =
    R"("protocol":"titan-control/1","scope":"control_only","backend":"none","gguf":false,"generation":false)";
constexpr View unsupported = "not_implemented";
constexpr View limit = "counter_exhausted";
constexpr View unknown = "unknown_operation";

void finish(std::streambuf& target, std::string text, std::optional<std::uint64_t> id) {
    if (id) text += ",\"id\":" + std::to_string(*id);
    text.push_back('}');
    wire::publish(target, text);
}

void error(std::streambuf& target, View reason, std::optional<std::uint64_t> id) {
    std::string out{R"({"event":"error","reason":")"};
    out.append(reason).push_back('"');
    finish(target, std::move(out), id);
}

struct Denied final : std::exception {
    Failure why;
    explicit Denied(Failure value) noexcept : why(value) {}
    const char* what() const noexcept override {
        if (why == Failure::not_implemented) return unsupported.data();
        if (why == Failure::counter_exhausted) return limit.data();
        return unknown.data();
    }
};

// The control scope owns no model slots, inference history or pending jobs.
// Counter reset is a checked transition in run(), not a side effect of recovery.
class Lifecycle final : public session::PortV1 {
    Counters counters_{};
    View refusal_{};
public:
    void synchronize() noexcept override {}
    void disarm() noexcept override {}
    void drop_slots() noexcept override {}
    void clear_policy() noexcept override {}
    void clear_history() noexcept override {}
    void observe() noexcept override {}
    void run(Op op) override {
        refusal_ = {};
        const auto next = advance(op, counters_);
        if (!next) throw Denied{next.error()};
        counters_ = *next;
    }
    void reject(View why) noexcept override {
        if (why == unsupported) refusal_ = unsupported;
        else if (why == limit) refusal_ = limit;
        else if (why == unknown) refusal_ = unknown;
        else if (why == "allocation_failed") refusal_ = "allocation_failed";
        else refusal_ = "internal_error";
    }
    [[nodiscard]] Counters state() const noexcept { return counters_; }
    [[nodiscard]] View refusal() const noexcept { return refusal_; }
};

template<session::RouteV1 Route>
class Channel final : public wire::PortV1 {
    std::streambuf& target_;
    session::Coordinator coordinator_;
    Lifecycle lifecycle_;
    Request current_{};
    View refusal_{};

public:
    explicit Channel(std::streambuf& target) : target_(target) {}
    wire::Envelope decode(View input) noexcept override {
        current_ = {};
        refusal_ = {};
        const auto parsed = parse(input);
        if (!parsed) return {parsed.error() == wire::Reject::invalid_id, wire::Id::invalid, false};
        current_ = *parsed;
        return {true, current_.id ? wire::Id::unsigned_integer : wire::Id::missing,
                current_.op == "quit"};
    }
    void reject(wire::Reject bad) override { error(target_, wire::message(bad), {}); }
    void execute(wire::Parts&) override {
        if (current_.op == "open_gguf" || current_.op == "load_model") {
            refusal_ = unsupported;
            return;
        }
        const auto result = coordinator_.process<Route>({session::Kind::text, current_.op}, lifecycle_);
        if (result == session::Result::rejected) refusal_ = lifecycle_.refusal();
        else if (result != session::Result::success) throw std::logic_error("unavailable coordinator");
    }
    void delta(std::span<const std::uint8_t>) override { throw wire::Closed::malformed_output; }
    void terminal() override {
        if (!refusal_.empty()) {
            error(target_, refusal_, current_.id);
            return;
        }
        if (current_.op != "reset" && current_.op != "status") throw wire::Closed::malformed_output;
        const auto count = lifecycle_.state();
        std::string text = current_.op == "reset" ? R"({"event":"reset")" : R"({"event":"status")";
        text += ",\"epoch\":" + std::to_string(count.epoch);
        text += ",\"statuses\":" + std::to_string(count.statuses);
        finish(target_, std::move(text), current_.id);
    }
};

template<wire::ReaderV1 Reader, session::RouteV1 Route>
void start(std::streambuf& in, std::streambuf& out, View mode) {
    Channel<Route> channel{out};
    std::string header{R"({"event":"service",)"};
    header.append(traits).append(R"(,"profile":")").append(mode).append("\"}");
    wire::publish(out, header);
    wire::serve<Reader>(in, channel);
}
} // namespace

void capabilities(std::streambuf& target) {
    std::string text{R"({"event":"capabilities",)"};
    text.append(traits).push_back('}');
    wire::publish(target, text);
}

void serve(std::streambuf& source, std::streambuf& target, Profile profile) {
    switch (profile) {
    case Profile::direct: return start<wire::Direct, session::Scan>(source, target, "direct");
    case Profile::staged: return start<wire::Staged, session::ByLength>(source, target, "staged");
    }
    throw std::invalid_argument("unsupported profile");
}
} // namespace titan::control::v1

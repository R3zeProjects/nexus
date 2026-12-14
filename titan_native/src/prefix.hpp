#pragma once
#include "titan/decoder.hpp"

#include <array>
#include <atomic>
#include <memory>

namespace titan::decoder::v1::detail {
/// Internal, one immutable prepared model per owner. There is no attach/import API.
struct Retention final {
    std::uint32_t tokens{},bytes{};
    bool operator==(const Retention&) const = default;
};
struct Geometry final {
    Count positions{},values{},workspace{};
};
[[nodiscard]] Count linear(Prompt,Prompt) noexcept;
[[nodiscard]] Count blocked(Prompt,Prompt) noexcept;
[[nodiscard]] std::unique_ptr<float[]> allocate_row(Count);

struct Policy final {
    static constexpr int version=1;
    using Matcher=Count (*)(Prompt,Prompt) noexcept;
    using Allocate=std::unique_ptr<float[]> (*)(Count);
    Matcher match=linear;
    Allocate allocate=allocate_row;
};

/// Only retained() may run concurrently. The sole writer never releases a
/// row in the reused prefix until after all attention operations cease.
class Prefix final {
    struct Cursor final { Count size{},values{},limit{}; };
    std::array<Token,max_context> ids_{};
    std::array<std::unique_ptr<float[]>,max_context> rows_{};
    Cursor cursor_{};
    Policy policy_;
    std::atomic<Retention> published_{Retention{}};
    void truncate(Count) noexcept;
public:
    static constexpr int version=1;
    explicit Prefix(Policy p={}) noexcept : policy_(p) {}
    ~Prefix()=default;
    Prefix(const Prefix&)=delete;
    Prefix(Prefix&&)=delete;
    Prefix& operator=(const Prefix&)=delete;
    Prefix& operator=(Prefix&&)=delete;

    /// Errors are decoder Failure values, caught at the decoder boundary.
    [[nodiscard]] Count start(Prompt,Geometry,Count budget);
    void append(Count position,Token);
    /// Borrow for one layer only, after append and before discard.
    [[nodiscard]] std::span<float> row(Count position) &;
    [[nodiscard]] std::span<const float> row(Count position) const &;
    [[nodiscard]] Prompt ids() const noexcept { return Prompt{ids_}.first(cursor_.size); }
    [[nodiscard]] Count width() const noexcept { return cursor_.values; }
    [[nodiscard]] Count size() const noexcept { return cursor_.size; }
    [[nodiscard]] Retention retained() const noexcept { return published_.load(std::memory_order_acquire); }
    void discard() noexcept;
    void publish() noexcept;
};

/// Only a private Prepared may bind this pair. No caller-supplied continuation.
/// The owner must publish only after complete rendering, or discard on any fault.
class Journal;
class Delta;
struct Recovery final {
    Journal* journal{};
    bool restore_only{};
    Delta* delta{};
};
struct Binding final { const wt::Store& store; Prefix& rows; Recovery recovery{}; };
[[nodiscard]] Result resume(Binding,Prompt,Token,Options,std::stop_token) noexcept;
} // namespace titan::decoder::v1::detail

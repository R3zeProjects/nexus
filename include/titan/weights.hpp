#pragma once

#include "titan/catalog.hpp"
#include "nexus_next/ledger.hpp"

#include <cstdint>
#include <expected>
#include <memory>
#include <memory_resource>
#include <span>
#include <stop_token>
#include <string_view>

namespace titan::weights::v1 {
using Count = std::uint64_t;
using View = std::string_view;
namespace input = titan::catalog::v1;

constexpr Count max_bytes = Count{64} << 20;
constexpr Count default_bytes = Count{1} << 20;
constexpr Count max_windows = 4096;
enum class Error : std::uint8_t {
    source, invalid_limits, invalid_range, store_closed, unknown_tensor, window_too_large,
    budget_exhausted, stale_budget, closed_budget, cancelled, allocation_failed, internal_error
};
struct Failure final {
    Error code{};
    input::Error cause{};
    Count offset{};  // last known byte position in the source, where available
};
template<class T> using Result = std::expected<T,Failure>;
[[nodiscard]] View reason(Failure) noexcept;

struct Options final {
    Count bytes = default_bytes;
    Count windows = 64;
    /// Optional, independently measured RAM allowance. Never redirected to another device.
    std::shared_ptr<const nexus::next::v1::Ledger> host{};
    /// A custom resource must allow concurrent allocate/deallocate on the requesting threads.
    std::shared_ptr<std::pmr::memory_resource> allocator{};
};
struct Slice final { Count offset{}, length{}; };
/// In-flight payload reservations, not the model's total size or the process RSS.
struct Stats final { Count live{}, peak{}, slots{}; };
struct Report final {
    Count tensors{}, bytes{}, windows{};
    std::uint32_t crc32{};  // diagnostic, not authentication
};

namespace detail { struct Payload; struct State; }

class Window final {
    friend class Store;
    std::unique_ptr<detail::Payload> payload_;
    explicit Window(std::unique_ptr<detail::Payload>) noexcept;
public:
    Window() noexcept;
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    Window(Window&&) noexcept;
    Window& operator=(Window&&) noexcept;
    void reset() noexcept;
    /// The bytes survive their source. This view does not outlive the window.
    [[nodiscard]] std::span<const std::byte> bytes() const & noexcept;
    std::span<const std::byte> bytes() const && = delete;
};

class Store final {
    std::shared_ptr<detail::State> state_;
    Count window_limit_{};
    explicit Store(std::shared_ptr<detail::State>, Count window_limit=0) noexcept;
public:
    Store() noexcept;
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;
    Store(Store&&) noexcept;
    Store& operator=(Store&&) noexcept;
    void reset() noexcept;
    /// One owned file for both metadata and subsequent reads.
    [[nodiscard]] static Result<Store> open(View path, const Options& = {}, std::stop_token = {}) noexcept;
    /// The provider owns all backing data or keeps it immutable and alive.
    /// Provide one reader per Store, never re-enter it from a callback.
    [[nodiscard]] static Result<Store> attach(std::shared_ptr<input::SourceV1>,
                                               const Options& = {}, std::stop_token = {}) noexcept;
    /// read() and stats() may run concurrently. Exclude move/reset during calls.
    [[nodiscard]] Result<Window> read(View name, Slice, std::stop_token = {}) const noexcept;
    /// Same open-source identity and extent checks as read(), no tensor window.
    [[nodiscard]] Result<void> verify(std::stop_token = {}) const noexcept;
    [[nodiscard]] Stats stats() const noexcept;
    [[nodiscard]] Count capacity() const noexcept;
    [[nodiscard]] Count window_slots() const noexcept;
    /// Smaller per-read limit over the same file, catalogue and accounting pool.
    /// No reservation here; concurrent views still share both global limits.
    [[nodiscard]] Result<Store> bounded_view(Count cap) const noexcept;
    [[nodiscard]] const input::Catalog* catalog() const & noexcept;
    const input::Catalog* catalog() const && = delete;
};

/// Consume all tensor bytes in descriptor order, excluding any padding.
[[nodiscard]] Result<Report> scan(const Store&, Count chunk, std::stop_token = {}) noexcept;
} // namespace titan::weights::v1

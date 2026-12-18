#pragma once
#include "nexus_next/budget.hpp"
#include <chrono>
#include <memory>

namespace nexus::next::v1 {
using BudgetClock = std::chrono::steady_clock;
inline constexpr auto sample_ttl = std::chrono::seconds{5};
struct Charge final {
    Bytes vram, ram, nvme;
    constexpr bool operator==(const Charge&) const noexcept = default;
};
enum class Source : std::uint8_t { unverified, measured };
struct Sample final {
    Charge ceiling;
    BudgetClock::time_point observed;
    Source source = Source::unverified;
};
enum class Strategy : std::uint8_t { aggressive, balanced, conservative };
struct Layer final {
    Bytes size;
    float density;
    Strategy strategy;
};

namespace detail { struct Account; }
class Ledger;

/// Один владелец, без копирования. Возврат квоты не останавливает саму работу.
class Lease final {
    friend class Ledger;
    std::shared_ptr<detail::Account> account_;
    Charge held_{};
    Lease(const std::shared_ptr<detail::Account>&, Charge) noexcept;
public:
    Lease() noexcept = default;
    ~Lease();
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&&) noexcept;
    Lease& operator=(Lease&&) noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return bool(account_); }
    [[nodiscard]] Charge held() const noexcept { return held_; }
    [[nodiscard]] BudgetResult<void> replace(Charge) noexcept;
    [[nodiscard]] BudgetResult<void> place(Layer) noexcept;
    [[nodiscard]] bool cancel() noexcept;
};

/// Локальный счётчик логических байтов. Не владеет физической памятью устройства.
class Ledger final {
    std::shared_ptr<detail::Account> account_;
    explicit Ledger(std::shared_ptr<detail::Account>) noexcept;
public:
    ~Ledger();
    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;
    Ledger(Ledger&&) noexcept;
    Ledger& operator=(Ledger&&) noexcept;
    [[nodiscard]] static BudgetResult<Ledger> open(Charge hard) noexcept;
    [[nodiscard]] BudgetResult<void> publish(Sample) const noexcept;
    [[nodiscard]] BudgetResult<Lease> claim(Charge) const noexcept;
    [[nodiscard]] BudgetResult<Lease> place(Layer) const noexcept;
    [[nodiscard]] BudgetResult<Charge> used() const noexcept;
};
} // namespace nexus::next::v1

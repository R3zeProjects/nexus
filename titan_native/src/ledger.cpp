#include "nexus_next/ledger.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <new>
#include <utility>

namespace nexus::next::v1 {
namespace detail {
/// Короткая секция на один вектор. Не опрашивать устройство и не вызывать клиента под ней.
class Gate final {
    std::atomic_flag occupied_ = ATOMIC_FLAG_INIT;
public:
    void lock() noexcept {
        while (occupied_.test_and_set(std::memory_order_acquire))
            occupied_.wait(true, std::memory_order_relaxed);
    }
    void unlock() noexcept {
        occupied_.clear(std::memory_order_release);
        occupied_.notify_one();
    }
};

struct Account final {
    Gate gate;
    const Charge hard;
    Charge used{};
    Sample last{{}, BudgetClock::time_point::min(), Source::unverified};
    bool closed = false;
    explicit Account(Charge limits) noexcept : hard(limits) {}

    void close() noexcept {
        const std::lock_guard<Gate> lock{gate};
        closed = true;
    }
};
} // namespace detail

namespace {
using detail::Gate;
using detail::Account;
using ErrorCode = BudgetError;
using Instant = BudgetClock::time_point;
static_assert(BudgetClock::is_steady);

bool fresh(Instant observed, Instant now) noexcept {
    return observed <= now && observed <= Instant::max() - sample_ttl
        && now < observed + sample_ttl;
}

constexpr Charge minimum(Charge a, Charge b) noexcept {
    return {std::min(a.vram, b.vram), std::min(a.ram, b.ram), std::min(a.nvme, b.nvme)};
}
constexpr Charge subtract(Charge used, Charge owned) noexcept {
    // Здесь owned берётся из непередаваемой записи, а не из запроса.
    return {Bytes{used.vram.count() - owned.vram.count()},
            Bytes{used.ram.count() - owned.ram.count()},
            Bytes{used.nvme.count() - owned.nvme.count()}};
}

constexpr bool fits(Bytes base, Bytes take, Bytes cap) noexcept {
    return base <= cap && take.count() <= cap.count() - base.count();
}

using Choices = std::array<Charge, 3>;
constexpr Choices choices(Charge single) noexcept { return {single, Charge{}, Charge{}}; }
Choices choices(Layer layer) noexcept {
    if (!layer.size.count() || !std::isfinite(layer.density) || layer.density < 0) return {};
    bool cpu_first{};
    switch (layer.strategy) {
    case Strategy::aggressive: break;
    case Strategy::balanced: cpu_first = layer.density <= 0.5F; break;
    case Strategy::conservative: cpu_first = true; break;
    default: return {};
    }
    const Charge gpu{layer.size, {}, {}};
    const Charge ram{{}, layer.size, {}};
    return {cpu_first ? ram : gpu, cpu_first ? gpu : ram, Charge{{}, {}, layer.size}};
}

/// Проверить все координаты; состояние не меняется до единственной записи used.
BudgetResult<Charge> exchange(Account& account, Charge owned, const Choices& options) noexcept {
    const std::lock_guard<Gate> lock{account.gate};
    if (account.closed) return std::unexpected(ErrorCode::closed);
    if (options.front() == Charge{}) return std::unexpected(ErrorCode::invalid_request);
    const auto& sample = account.last;
    if (sample.source != Source::measured || !fresh(sample.observed, BudgetClock::now()))
        return std::unexpected(ErrorCode::stale_sample);
    const auto base = subtract(account.used, owned);
    for (const auto& take : options) {
        if (take == Charge{}) break;
        if (!fits(base.vram, take.vram, sample.ceiling.vram) ||
            !fits(base.ram, take.ram, sample.ceiling.ram) ||
            !fits(base.nvme, take.nvme, sample.ceiling.nvme)) continue;
        account.used = {Bytes{base.vram.count() + take.vram.count()},
                        Bytes{base.ram.count() + take.ram.count()},
                        Bytes{base.nvme.count() + take.nvme.count()}};
        return take;
    }
    return std::unexpected(ErrorCode::exhausted);
}
} // namespace

Ledger::Ledger(std::shared_ptr<Account> p) noexcept : account_(std::move(p)) {}
Ledger::Ledger(Ledger&&) noexcept = default;
Ledger& Ledger::operator=(Ledger&& other) noexcept {
    if (this != &other) {
        if (account_) account_->close();
        account_ = std::move(other.account_);
    }
    return *this;
}
Ledger::~Ledger() {
    if (account_) account_->close();
}
BudgetResult<Ledger> Ledger::open(Charge hard) noexcept {
    try {
        return Ledger{std::make_shared<Account>(hard)};
    } catch (const std::bad_alloc&) {
        return std::unexpected(ErrorCode::allocation_failed);
    }
}
BudgetResult<void> Ledger::publish(Sample sample) const noexcept {
    if (!account_) return std::unexpected(ErrorCode::closed);
    const std::lock_guard<Gate> lock{account_->gate};
    auto& previous = account_->last;
    // Отказ новой телеметрии не даёт разрешения продолжать по старой.
    previous.source = Source::unverified;
    if (sample.source != Source::measured) return std::unexpected(ErrorCode::untrusted_sample);
    if (sample.observed <= previous.observed || !fresh(sample.observed, BudgetClock::now()))
        return std::unexpected(ErrorCode::stale_sample);
    sample.ceiling = minimum(account_->hard, sample.ceiling);
    previous = sample;
    return {};
}
BudgetResult<Lease> Ledger::claim(Charge charge) const noexcept {
    if (!account_) return std::unexpected(ErrorCode::closed);
    const auto item = exchange(*account_, {}, choices(charge));
    if (!item) return std::unexpected(item.error());
    return Lease{account_, *item};
}
BudgetResult<Lease> Ledger::place(Layer layer) const noexcept {
    if (!account_) return std::unexpected(ErrorCode::closed);
    const auto item = exchange(*account_, {}, choices(layer));
    if (!item) return std::unexpected(item.error());
    return Lease{account_, *item};
}
BudgetResult<Charge> Ledger::used() const noexcept {
    if (!account_) return std::unexpected(ErrorCode::closed);
    const std::lock_guard<Gate> lock{account_->gate};
    return account_->used;
}

Lease::Lease(const std::shared_ptr<Account>& owner, Charge held) noexcept : account_(owner), held_(held) {}
Lease::Lease(Lease&& other) noexcept
    : account_(std::move(other.account_)), held_(std::exchange(other.held_, {})) {}
Lease& Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        (void)cancel();
        account_ = std::move(other.account_);
        held_ = std::exchange(other.held_, {});
    }
    return *this;
}
Lease::~Lease() { (void)cancel(); }
bool Lease::cancel() noexcept {
    if (!account_) return false;
    {
        const std::lock_guard<Gate> lock{account_->gate};
        account_->used = subtract(account_->used, held_);
    }
    held_ = {};
    account_.reset();
    return true;
}
BudgetResult<void> Lease::replace(Charge target) noexcept {
    if (!account_) return std::unexpected(ErrorCode::inactive);
    const auto item = exchange(*account_, held_, choices(target));
    if (!item) return std::unexpected(item.error());
    held_ = *item;
    return {};
}
BudgetResult<void> Lease::place(Layer layer) noexcept {
    if (!account_) return std::unexpected(ErrorCode::inactive);
    const auto item = exchange(*account_, held_, choices(layer));
    if (!item) return std::unexpected(item.error());
    held_ = *item;
    return {};
}
} // namespace nexus::next::v1

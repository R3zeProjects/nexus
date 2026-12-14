#pragma once
#include "nexus_next/execution.hpp"
#include <memory>
#include <utility>

namespace nexus::next::v1 {
enum class ContextFault : std::uint8_t {
    geometry, draft, threads, type, unpaired, strict, strict_kv, float_kv, device,
    top1, expert, share, pages, demand_mode, demand_unavailable, telemetry, overflow,
    failed, vk_rejected, mismatch, policy, control
};
template<class T> using ContextResult=std::expected<T,ContextFault>;
[[nodiscard]] std::string_view context_reason(ContextFault) noexcept;

enum class PageMode : std::uint8_t { automatic, demand, eager };
enum class DeviceClass : std::uint8_t { cpu, vulkan, other_gpu };
enum class FlashMode : std::uint8_t { automatic, disabled, enabled };
struct ThreadCount final {
    int token=1,batch=1;
    constexpr bool operator==(const ThreadCount&) const noexcept=default;
};
struct ContextModes final {
    DeviceClass device=DeviceClass::cpu;
    bool graph=false, stateful=false, strict=false, float_only=false;
    constexpr bool operator==(const ContextModes&) const noexcept=default;
};
struct ExpertCache final {
    MiB size{};
    int share{};
    bool split{};
    constexpr bool operator==(const ExpertCache&) const noexcept=default;
};
struct KvRequest final {
    CachePair pair{};
    PageMode pages=PageMode::automatic;
    constexpr bool operator==(const KvRequest&) const noexcept=default;
};
struct ContextRequest final {
    Geometry frame{256,16,16,0};
    ThreadCount threads{};
    ContextModes mode{};
    KvRequest kv{};
    ExpertCache experts{};
    constexpr bool operator==(const ContextRequest&) const noexcept=default;
};
struct ContextShape final {
    std::uint32_t capacity{},outputs{},rollback{};
    constexpr bool operator==(const ContextShape&) const noexcept=default;
};
struct PagePolicy final {
    bool active=false, demand=false;
    Bytes minimum{};
    constexpr bool operator==(const PagePolicy&) const noexcept=default;
};
struct ContextPlan final {
    ContextRequest input;
    ContextShape shape;
    PagePolicy pages;
    Bytes expert_bytes;
    FlashMode flash;
    [[nodiscard]] bool offload() const noexcept { return input.mode.device!=DeviceClass::cpu; }
    constexpr bool operator==(const ContextPlan&) const noexcept=default;
};
struct PageStats final {
    Bytes mapped{},fallback{};
    Count buffers{},small_pages{};
    constexpr bool operator==(const PageStats&) const noexcept=default;
};
struct ContextActual final {
    struct Extents {
        std::uint32_t capacity{},per_sequence{},batch{},micro{},sequences{};
        constexpr bool operator==(const Extents&) const noexcept=default;
    } shape{};
    ThreadCount threads{};
    std::uint32_t rollback{};
    constexpr bool operator==(const ContextActual&) const noexcept=default;
};

template<class T> concept CapacityV1=requires {
    requires T::version==1;
    requires std::same_as<decltype(&T::round), std::uint32_t (*)(std::uint32_t) noexcept>;
};
namespace context_detail {
[[nodiscard]] ContextResult<ContextPlan> resolve(ContextRequest) noexcept;
}
template<CapacityV1 Capacity>
[[nodiscard]] ContextResult<ContextPlan> plan_context(ContextRequest q) noexcept {
    auto decision=context_detail::resolve(q);
    if (!decision) return decision;
    const auto requested=static_cast<std::uint32_t>(q.frame.context);
    const auto actual=Capacity::round(requested);
    if (actual<requested || actual-requested>=256 || actual%256!=0) return std::unexpected(ContextFault::policy);
    decision->shape.capacity=actual;
    return decision;
}
[[nodiscard]] ContextResult<void> check_pages(const ContextPlan&,PageStats) noexcept;
[[nodiscard]] ContextResult<void> check_actual(const ContextPlan&,ContextActual) noexcept;

template<class P> concept ScopeV1=requires(typename P::State* state) {
    requires P::version==1;
    { P::exchange(state) } noexcept -> std::same_as<typename P::State*>;
};
/// Заимствованная область только в текущем потоке. Запрещены перенос и копирование.
template<ScopeV1 Slot>
class PageScope final {
    typename Slot::State* previous_;
public:
    explicit PageScope(typename Slot::State* state) noexcept : previous_(Slot::exchange(state)) {}
    ~PageScope() { Slot::exchange(previous_); }
    PageScope(const PageScope&)=delete;
    PageScope& operator=(const PageScope&)=delete;
    PageScope(PageScope&&)=delete;
    PageScope& operator=(PageScope&&)=delete;
};

template<class P> concept ContextProviderV1=requires(P& p,const ContextPlan& plan,
                                                   PageStats& stats,typename P::Resource* resource) {
    requires P::version==1;
    { p.create(plan,stats) } -> std::same_as<ContextResult<typename P::Resource*>>;
    { p.observe(resource) } -> std::same_as<ContextResult<ContextActual>>;
    { p.verify(resource) } -> std::same_as<ContextResult<void>>;
    { P::release(resource) } noexcept -> std::same_as<void>;
};

template<ContextProviderV1 Provider>
class ContextOwner final {
    using Resource=typename Provider::Resource;
    struct Close { void operator()(Resource* value) const noexcept { Provider::release(value); } };
    std::unique_ptr<Resource,Close> handle_;
    PageStats pages_{};
    ContextActual actual_{};
public:
    ContextOwner()=default;
    ~ContextOwner()=default;
    ContextOwner(const ContextOwner&)=delete;
    ContextOwner& operator=(const ContextOwner&)=delete;
    ContextOwner(ContextOwner&& from) noexcept
        : handle_(std::move(from.handle_)),pages_(std::exchange(from.pages_,{})),
          actual_(std::exchange(from.actual_,{})) {}
    ContextOwner& operator=(ContextOwner&& from) noexcept {
        if (this!=&from) {
            handle_=std::move(from.handle_);
            pages_=std::exchange(from.pages_,{});
            actual_=std::exchange(from.actual_,{});
        }
        return *this;
    }
    void reset() noexcept { handle_.reset(); pages_={}; actual_={}; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_!=nullptr; }
    [[nodiscard]] Resource* get() const & noexcept { return handle_.get(); }
    Resource* get() const &&=delete;
    [[nodiscard]] PageStats pages() const noexcept { return pages_; }
    [[nodiscard]] ContextActual actual() const noexcept { return actual_; }

    /// После получения ресурса он защищён владельцем до любой проверки или исключения.
    template<CapacityV1 Capacity>
    [[nodiscard]] static ContextResult<ContextOwner> open(ContextRequest q,Provider& provider) {
        const auto plan=plan_context<Capacity>(q);
        if (!plan) return std::unexpected(plan.error());
        ContextOwner pending;
        auto raw=provider.create(*plan,pending.pages_);
        if (raw) pending.handle_.reset(*raw);
        if (const auto ok=check_pages(*plan,pending.pages_); !ok) return std::unexpected(ok.error());
        if (!raw) return std::unexpected(raw.error());
        if (!pending) return std::unexpected(ContextFault::failed);
        const auto seen=provider.observe(pending.get());
        if (!seen) return std::unexpected(seen.error());
        if (auto match=check_actual(*plan,*seen); !match) return std::unexpected(match.error());
        pending.actual_=*seen;
        if (auto post=provider.verify(pending.get()); !post) return std::unexpected(post.error());
        return pending;
    }
};
} // namespace nexus::next::v1

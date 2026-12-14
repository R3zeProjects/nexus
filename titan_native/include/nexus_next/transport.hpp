#pragma once
#include "nexus_next/decode.hpp"
#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace nexus::next::v1::transport {

using Samples=std::array<double,4>;
inline constexpr auto step_limit=std::uint32_t{1}<<20U;
inline constexpr auto max_duration=std::numeric_limits<double>::max()/268435456.0;
[[nodiscard]] std::uint64_t required_room(unsigned threads);

// Positive, bounded inputs only. No allocations and no changes to caller storage.
struct Sorted {
    static constexpr int version=1;
    [[nodiscard]] static double center(Samples) noexcept;
};
struct Network {
    static constexpr int version=1;
    [[nodiscard]] static double center(Samples) noexcept;
};
template<class T>
concept MedianV1=requires(Samples sample) {
    requires T::version==1;
    { T::center(sample) } noexcept -> std::same_as<double>;
};

struct Report {
    std::uint32_t steps{},probes{},rounds{},changes{},guarded{},switched{},band_steps{};
    std::uint32_t next_test{};
    bool use_bands{},last{};
    double probe_shared_us{},probe_bands_us{},estimated_trial_tax_us{};
    double typical_shared_us{},typical_bands_us{};
    bool operator==(const Report&) const = default;
};

// Control-plane calls are made only from the request owner, never from row workers.
template<class T>
concept StepV1=requires(T& port,bool mode) {
    requires T::version==1;
    {port.room()} -> std::same_as<std::uint64_t>;
    {port.sync()} -> std::same_as<void>;
    {port.bands(mode)} -> std::same_as<void>;
    {port.start()} -> std::same_as<void>;
    {port.submit()} -> std::same_as<void>;
    {port.elapsed()} -> std::same_as<double>;
};

namespace detail {
struct Trials {
    Samples shared{},bands{};
    std::uint32_t guard_until{};
    unsigned index{};
};
struct Pending {
    bool ready{},pressure{},trial{},bands{};
};
struct Centers {double shared,bands;};
[[nodiscard]] Pending select(const Report& current,const Trials& window,bool pressure);
[[nodiscard]] bool account(Report& current,Trials& window,Pending plan,double us) noexcept;
void finish(Report& current,const Trials& window,Centers center) noexcept;
}

// One instance per request. A pending action is private until a successful observe().
template<MedianV1 Policy>
class Controller final {
    Report committed_{};
    detail::Trials window_{};
    detail::Pending pending_{};
public:
    static constexpr int version=1;
    Controller()=default;
    ~Controller()=default;
    Controller(const Controller&)=delete;
    Controller& operator=(const Controller&)=delete;
    Controller(Controller&&)=delete;
    Controller& operator=(Controller&&)=delete;

    [[nodiscard]] const Report& stats() const noexcept {return committed_;}
    [[nodiscard]] bool check_pressure() const noexcept {return committed_.steps%32U==0U;}
    [[nodiscard]] bool choose(bool pressure=false) {
        if (pending_.ready) throw std::logic_error("transport_sequence");
        pending_=detail::select(committed_,window_,pressure);
        return pending_.bands;
    }
    void discard() noexcept {pending_={};}
    void observe(double us) {
        if (!pending_.ready) throw std::logic_error("transport_sequence");
        if (detail::account(committed_,window_,pending_,us)) {
            detail::finish(committed_,window_,{Policy::center(window_.shared),Policy::center(window_.bands)});
        }
        discard();
    }

    template<StepV1 T>
    void run(T& port,unsigned threads) {
        if (pending_.ready) throw std::logic_error("transport_sequence");
        if (committed_.steps>=step_limit) throw std::length_error("transport_step_limit");
        const auto room=required_room(threads);
        const auto bands=choose(check_pressure() && port.room()<room);
        try {
            if (bands!=committed_.last) {
                port.sync();
                port.bands(bands);
            }
            port.start();
            port.submit();
            port.sync();
            observe(port.elapsed());
        } catch (...) {
            // Do not retry. The caller must invalidate the possibly modified device state.
            discard();
            throw;
        }
    }
};

// CPU graph bridge: never throw across the backend ABI, including on supplier failure.
template<decode::PickingV1 Rule>
[[nodiscard]] decode::Id top_one(const float* scores,std::int64_t width) noexcept {
    if (!scores || width<1 || width>std::numeric_limits<decode::Id>::max()) return -1;
    try {
        const auto result=Rule::pick({scores,static_cast<std::size_t>(width)});
        return result>=0 && result<width ? result : -1;
    } catch (...) {return -1;}
}
} // namespace nexus::next::v1::transport

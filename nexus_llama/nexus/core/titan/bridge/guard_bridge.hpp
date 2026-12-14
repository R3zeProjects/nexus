#pragma once

#include "nexus_next/guard.hpp"
#include "budget_bridge.hpp"
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace nexus::next::bridge {
namespace rg=::nexus::next::v1::guard;
#ifdef NEXT_BITS
using GuardClock=rg::Absolute;
#else
using GuardClock=rg::Elapsed;
#endif
static_assert(rg::ClockV1<GuardClock>);

template<class Owner>
class LiveProbe final:public rg::ProbeV1 {
    Owner& limits_;
public:
    explicit LiveProbe(Owner& parent) noexcept:limits_(parent) {}
    rg::Tick now() override {
        using Clock=std::chrono::steady_clock;
        static_assert(Clock::is_steady);
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }
    rg::Marker marker() override {
        const auto& file=limits_.cfg.cancel;
        const std::filesystem::path path{std::u8string{file.begin(),file.end()}};
        std::error_code ec;
        const auto present=std::filesystem::exists(path,ec);
        if (ec) return rg::Marker::failed;
        return present ? rg::Marker::present : rg::Marker::absent;
    }
    rg::Host host() override {
        const auto h=limits_.sample_host();
        return {budget::Bytes{h.available},budget::Bytes{h.rss}};
    }
    budget::Bytes gpu_free() override {return budget::Bytes{limits_.gpu_free()};}
};

template<class Owner>
class ActiveGuard final {
    LiveProbe<Owner> probe_;
    rg::Gate gate_;
    const rg::Thresholds thresholds_;
    std::atomic<rg::Reason> failure_{rg::Reason::ok};

    static void require(rg::Reason reason) {
        if (reason!=rg::Reason::ok) throw std::runtime_error(rg::message(reason).data());
    }
    [[nodiscard]] rg::Reason test(bool selected) noexcept {
        auto current=thresholds_;
        current.device=selected;
        return gate_.check(current);
    }
public:
    explicit ActiveGuard(Owner& parent):probe_(parent),
        gate_(std::in_place_type<GuardClock>,probe_,!parent.cfg.cancel.empty()),
        thresholds_{bytes(parent.cfg.ram_free_mib),bytes(parent.cfg.working_mib),
                    bytes(parent.cfg.gpu_free_mib),false} {}
    void start(int timeout_ms) {
        require(gate_.begin(timeout_ms));
        failure_.store(rg::Reason::ok);
    }
    void cancel() noexcept {(void)gate_.cancel();}
    [[nodiscard]] bool aborted() noexcept {return gate_.poll()!=rg::Reason::ok;}
    void control() {require(gate_.poll());}
    void check(bool selected) {require(test(selected));}
    [[nodiscard]] bool progress(bool selected) noexcept {
        const auto result=test(selected);
        if (result==rg::Reason::ok) return true;
        failure_.store(result);
        return false;
    }
    [[nodiscard]] std::string_view failure() const noexcept {return rg::message(failure_.load());}
};
} // namespace nexus::next::bridge

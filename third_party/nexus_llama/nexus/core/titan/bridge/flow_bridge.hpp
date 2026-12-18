#pragma once
#include "nexus_next/flow.hpp"
// The original conformance harness gets std::this_thread from prefill-flow.hpp.
#include <thread>
namespace nexus::next::bridge {
namespace input=::nexus::next::v1::flow;
#ifdef NEXT_BITS
using SplitRule=input::Quotient;
#else
using SplitRule=input::Remainder;
#endif
using InputPlanner=input::Planner<SplitRule>;
}

// Source compatibility for the public worker fields and unchanged conformance tests.
namespace nx {
using InputSpan=::nexus::next::v1::flow::Span;
using InputFlowStats=::nexus::next::v1::flow::Stats;
using FlowChoice=::nexus::next::v1::flow::Plan;
using PackMeter=::nexus::next::v1::flow::Meter;
inline constexpr auto max_input_slots=::nexus::next::v1::flow::capacity_limit;

inline InputSpan next_span(std::size_t first,std::size_t total,std::size_t batch,std::size_t stride) {
    return ::nexus::next::bridge::SplitRule::next({first,total,batch,stride});
}
template<class Prepare,class Consume>
InputFlowStats input_flow(std::size_t first,std::size_t total,std::size_t batch,std::size_t stride,
                          std::size_t slots,Prepare prepare,Consume consume) {
#ifdef NX_PREFILL_TEST_FULL
    auto full=[](std::size_t end,std::size_t start) noexcept {NX_PREFILL_TEST_FULL(end,start);};
#else
    ::nexus::next::v1::flow::NoSignal full;
#endif
    return ::nexus::next::v1::flow::run<::nexus::next::bridge::SplitRule>(
        {first,total,batch,stride},slots,prepare,consume,full);
}

class FlowPolicy final {
    ::nexus::next::bridge::InputPlanner planner_;
public:
    static constexpr int adaptive=::nexus::next::v1::flow::automatic;
    static constexpr std::uint64_t min_room=::nexus::next::v1::flow::minimum_room;
    FlowChoice decide(int requested,std::size_t first,std::size_t total,std::size_t batch,
                      std::size_t stride,std::uint64_t room) const {
        return planner_.decide(requested,{first,total,batch,stride},room);
    }
    void record(std::size_t ids,std::size_t batch,std::size_t slots,const PackMeter& sample) {
        planner_.record(ids,batch,slots,sample);
    }
};
}

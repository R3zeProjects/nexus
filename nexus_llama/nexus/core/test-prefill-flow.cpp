#include <atomic>
#include <chrono>
#include <iostream>
#include <string>

static std::atomic<bool> blocked_after_wrap{false};
#define NX_PREFILL_TEST_FULL(written, read) \
    do { if ((read)==10 && (written)==12) blocked_after_wrap.store(true); } while (false)
#include "prefill-flow.hpp"
#undef NX_PREFILL_TEST_FULL
#include "flow-policy.hpp"

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("prefill flow invariant failed");
}

void check(size_t capacity, size_t stride, size_t first, size_t n) {
    std::array<std::atomic<bool>,nx::max_input_slots> owned;
    for (auto & slot:owned) slot.store(false);
    size_t cursor = first, count = 0;
    auto stats = nx::input_flow(first,n,23,stride,capacity,
        [&](size_t i,nx::InputSpan) {
            require(i<capacity && !owned[i].exchange(true));
        },
        [&](size_t i,nx::InputSpan s) {
            require(i<capacity && owned[i].load());
            require(s.first==cursor && s.count && s.count<=23 && s.count<=n-cursor);
            if (stride) require(s.count <= stride-cursor%stride);
            cursor+=s.count;
            ++count;
            require(s.last==(cursor==n));
            if (count==1) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            if (count%7==0) std::this_thread::yield();
            require(owned[i].exchange(false));
        });
    require(cursor==n && count==stats.batches);
    require(stats.high_water<=capacity && stats.live_ids_peak<=23*capacity);
    if (count==1) require(stats.slots==1);
    for (auto & slot:owned) require(!slot.load());
}

void fault(bool producer) {
    size_t consumed = 0;
    blocked_after_wrap.store(false);
    try {
        nx::input_flow(0,10000,1,0,2,
            [=](size_t,nx::InputSpan s) {
                if (producer && s.first==10) throw std::runtime_error("input failure");
            },
            [&](size_t,nx::InputSpan s) {
                if (!producer && s.first==10) {
                    // Require both slots occupied after five wraps, not a
                    // timing guess. The hook runs under the queue lock, so the
                    // catch cannot take it until the producer is waiting.
                    auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
                    while (!blocked_after_wrap.load() && std::chrono::steady_clock::now()<limit)
                        std::this_thread::yield();
                    require(blocked_after_wrap.load());
                    throw std::runtime_error("cancelled");
                }
                ++consumed;
            });
    } catch (const std::runtime_error & e) {
        require(std::string(e.what())==(producer?"input failure":"cancelled"));
        require(producer ? consumed<=10 : consumed==10 && blocked_after_wrap.load());
        return;
    }
    throw std::runtime_error("ignored fault");
}
}

int main() {
    nx::FlowPolicy p;
    const auto ok=nx::FlowPolicy::min_room;
    auto mode=[&](){ return p.decide(-1,0,320,32,0,ok).slots; };
    require(mode()==1 && p.decide(0,0,320,32,0,ok).slots==0);
    require(p.decide(4,0,320,32,0,ok).slots==4);
    require(p.decide(4,0,320,32,0,ok-1).slots==1);
    require(p.decide(4,0,7000,1025,0,ok).slots==1);
    nx::PackMeter expensive{2000000,40000000,42000000,0,320};
    for (int i=0;i<3;i++) {
        require(mode()==1);
        p.record(320,32,1,expensive);
    }
    require(p.decide(-1,0,320,32,16,ok).slots==1);
    require(p.decide(-1,0,33,32,0,ok).slots==1);
    require(p.decide(-1,0,320,32,0,ok-1).slots==1);
    require(p.decide(-1,0,5000,32,0,ok).slots==1);
    for (int i=0;i<8;i++) {
        require(mode()==2);
        p.record(320,32,2,expensive);
    }
    require(mode()==1);
    p.record(320,32,1,{10000,10000000,10100000,0,320});
    require(mode()==1);
    for (int bad:{-2,5}) {
        bool rejected=false;
        try { p.decide(bad,0,320,32,0,ok); }
        catch (const std::invalid_argument &) { rejected=true; }
        require(rejected);
    }
    for (size_t cap=1;cap<=nx::max_input_slots;++cap) {
        check(cap,0,0,0); check(cap,0,3,7);
        check(cap,13,5,50003); check(cap,0,0,50109);
    }
    for (const size_t invalid: {0u,5u}) {
        auto cb=[](size_t,nx::InputSpan){};
        bool rejected=false;
        try { nx::input_flow(0,1,1,0,invalid,cb,cb); }
        catch (const std::invalid_argument &) { rejected=true; }
        require(rejected);
    }
    fault(true); fault(false);
    check(2,7,3,109);
    std::cout << "prefill flow: bounded ownership, order, wrap, end, errors and cancellation OK\n";
}

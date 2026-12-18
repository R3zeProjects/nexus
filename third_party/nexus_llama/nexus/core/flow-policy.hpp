#pragma once

// Policy and measurements contain no model buffers or text. The same spans,
// checkpoint grid, input ids, precision and decode sequence apply to all plans.
#include "prefill-flow.hpp"
#include <cstdint>
#include <array>
#include <cmath>

namespace nx {
struct FlowChoice {
    size_t slots;
    const char * reason;
};
struct PackMeter {
    uint64_t pack_ns=0, compute_ns=0, wall_ns=0;
    size_t reused_rows=0, submitted=0;
};

// Only measured requests are used. No synthetic traffic, warm-up replays,
// prompt caches or background probes. One history per worker and span bucket.
class FlowPolicy {
    struct Band {
        unsigned samples=0;
        std::array<double,3> ratios{};
        std::array<uint64_t,3> prepare{};
        unsigned staged=0;
        bool warrants_staging() const {
            if (samples < 3 || staged >= 8) return false;
            for (size_t i=0; i<3; ++i) {
                if (prepare[i] < 150000 || ratios[i] < .02) return false;
            }
            return true;
        }
    };
    std::array<Band,3> bands{};
    static size_t key(size_t ids, size_t batch) {
        const auto count=1+(ids-1)/batch;
        return count<8 ? 0 : count<32 ? 1 : 2;
    }
public:
    static constexpr int adaptive=-1;
    static constexpr uint64_t min_room=8ull<<20;
    // Old numeric modes are still available. Adaptive mode deliberately
    // starts serial: an extra thread cannot help a compute-dominated request.
    FlowChoice decide(int requested, size_t first, size_t total, size_t batch,
                      size_t stride, uint64_t room) const {
        if (requested<adaptive || requested>int(max_input_slots) || !batch || first>total)
            throw std::invalid_argument("invalid_flow_policy");
        if (!requested || first==total) return {0,"bypass"};
        if (requested==1) return {1,nullptr};
        if (next_span(first,total,batch,stride).last) return {1,"single_batch"};
        const size_t wanted=requested==adaptive ? 2 : size_t(requested);
        if (batch>4096/wanted) return {1,"batch_guard"};
        if (room<min_room) return {1,"headroom_guard"};
        if (requested==adaptive) {
            if (stride) return {1,"checkpoint_grid"};
            if ((total-first-1)/batch < 3) return {1,"short_prompt"};
            if (!bands[key(total-first,batch)].warrants_staging()) return {1,"compute_bound_or_cold"};
        }
        return {wanted,nullptr};
    }
    void record(size_t ids,size_t batch,size_t slots,const PackMeter & m) {
        if (!ids || !batch || !slots || !m.pack_ns || !m.compute_ns || m.submitted!=ids) return;
        auto & b=bands[key(ids,batch)];
        if (slots>1) { ++b.staged; return; }
        b.staged=0;
        auto i=b.samples%3;
        b.ratios[i]=double(m.pack_ns)/double(m.compute_ns);
        b.prepare[i]=m.pack_ns;
        ++b.samples;
    }
};
} // namespace nx

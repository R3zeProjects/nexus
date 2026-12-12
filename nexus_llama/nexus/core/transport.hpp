#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// An optional CPU transport controller. Probe the two already exact row
// schedulers on real consecutive decode steps. Never replay a token, predict
// an expert or change an activation/weight. All state belongs to one request.
namespace nx {
struct Transport {
    // False = queued chunks and shared quantization. True = worker-private
    // activation and contiguous static row bands. Two ABBA quads balance
    // mild drift across neighbouring sequence lengths.
    static constexpr unsigned pattern=0x66;
    std::array<double,4> shared{},bands{};
    uint32_t steps=0,probes=0,rounds=0,changes=0,guarded=0,switched=0,band_steps=0;
    uint32_t first_ix=0,next_test=0,guard_until=0;
    bool use_bands=false,last=false,trial=false;
    double probe_shared_us=0,probe_bands_us=0,estimated_trial_tax_us=0;
    double typical_shared_us=0,typical_bands_us=0;
    static double mid(std::array<double,4> v) {
        std::sort(v.begin(),v.end());return (v[1]+v[2])*0.5;
    }
    bool check_pressure() const { return (steps%32)==0; }
    bool choose(bool pressure=false) {
        if (pressure) {
            // Fixed headroom guard. Drop an unfinished training window.
            guard_until=steps+32;next_test=guard_until;first_ix=0;
            use_bands=false;
        }
        trial=steps>=next_test;
        if (steps<guard_until) ++guarded;
        const bool selected=trial ? bool((pattern>>first_ix)&1u) : use_bands;
        switched+=selected!=last;last=selected;
        return selected;
    }
    void observe(double us) {
        ++steps; band_steps+=last;
        if (!trial) return;
        ++probes;
        if (!(us>0) || !std::isfinite(us)) {
            use_bands=false;first_ix=0;next_test=steps+64;return;
        }
        // 0,3,4,7 are shared; 1,2,5,6 are bands.
        constexpr unsigned at[8]={0,0,1,1,2,2,3,3};
        if (last) {
            bands[at[first_ix]]=us;probe_bands_us+=us;
        } else {
            shared[at[first_ix]]=us;probe_shared_us+=us;
        }
        if (++first_ix!=8) return;
        first_ix=0;++rounds;
        typical_shared_us=mid(shared);typical_bands_us=mid(bands);
        // Hysteresis: prefer the known dynamic path until bands have a
        // meaningful advantage. Require agreement in both ABBA quads.
        const bool better=(bands[0]+bands[1]<shared[0]+shared[1]) &&
                          (bands[2]+bands[3]<shared[2]+shared[3]) &&
                          typical_bands_us < typical_shared_us*(use_bands?0.98:0.90);
        changes+=better!=use_bands;use_bands=better;
        estimated_trial_tax_us+=4*std::abs(typical_shared_us-typical_bands_us);
        // Congested private path: don't keep increasing its load. Otherwise
        // sample again sooner to adapt to a change in relative throughput.
        next_test=steps+(typical_bands_us>1.3*typical_shared_us?192u:64u);
    }
};
} // namespace nx

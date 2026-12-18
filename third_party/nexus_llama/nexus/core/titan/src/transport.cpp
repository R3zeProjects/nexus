#include "nexus_next/transport.hpp"
#include <algorithm>
#include <cmath>

namespace nexus::next::v1::transport {
std::uint64_t required_room(unsigned threads) {
    if (!threads || threads>512U) throw std::invalid_argument("invalid_transport_threads");
    return std::max(std::uint64_t{16}<<20U,std::uint64_t{threads}<<16U);
}

double Sorted::center(Samples data) noexcept {
    std::sort(data.begin(),data.end());
    return (data[1]+data[2])*0.5;
}
double Network::center(Samples data) noexcept {
    const auto compare=[](double& a,double& b) {if (a>b) std::swap(a,b);};
    compare(data[0],data[1]);
    compare(data[2],data[3]);
    compare(data[0],data[2]);
    compare(data[1],data[3]);
    return (data[1]+data[2])*0.5;
}

namespace detail {
Pending select(const Report& current,const Trials& window,bool pressure) {
    if (current.steps>=step_limit) throw std::length_error("transport_step_limit");
    constexpr std::array<bool,4> order{false,true,true,false};
    const bool trial=!pressure && current.steps>=current.next_test;
    const bool bands=!pressure && (trial ? order[window.index%4U] : current.use_bands);
    return {true,pressure,trial,bands};
}

bool account(Report& r,Trials& w,Pending plan,double us) noexcept {
    if (plan.pressure) {
        w.guard_until=r.steps+32U;
        r.next_test=w.guard_until;
        r.use_bands=false;
        w.index=0;
    }
    r.guarded+=r.steps<w.guard_until;
    ++r.steps;
    r.switched+=r.last!=plan.bands;
    r.last=plan.bands;
    r.band_steps+=r.last;
    if (!plan.trial) return false;
    ++r.probes;
    if (!(us>0.0 && us<=max_duration)) {
        w.index=0;
        r.use_bands=false;
        r.next_test=r.steps+64U;
        return false;
    }
    auto& series=plan.bands ? w.bands : w.shared;
    series[w.index/2U]=us;
    (plan.bands ? r.probe_bands_us : r.probe_shared_us)+=us;
    if (++w.index<8U) return false;
    w.index=0;
    return true;
}

void finish(Report& r,const Trials& w,Centers center) noexcept {
    const auto wins=[&w](unsigned i) {
        return w.bands[i]+w.bands[i+1U]<w.shared[i]+w.shared[i+1U];
    };
    const auto threshold=r.use_bands ? 0.98 : 0.90;
    const bool prefer=wins(0) && wins(2) && center.bands<center.shared*threshold;
    ++r.rounds;
    r.changes+=prefer!=r.use_bands;
    r.use_bands=prefer;
    r.typical_shared_us=center.shared;
    r.typical_bands_us=center.bands;
    r.estimated_trial_tax_us+=4*std::abs(center.shared-center.bands);
    r.next_test=r.steps+(center.bands>1.30*center.shared ? 192U : 64U);
}
}
} // namespace nexus::next::v1::transport

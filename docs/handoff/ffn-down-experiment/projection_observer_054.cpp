// Read-only probe of .54's existing Observer seam; not a runtime change.
#include "qcpu_detail.hpp"
#include "titan/qwen2_chat.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <sys/resource.h>

namespace d=titan::qcpu::v1::detail;
namespace q=titan::qcpu::v1;
namespace b=titan::qwen2::v1;
namespace w=titan::weights::v1;

struct Probe final : d::Observer {
    using Clock=std::chrono::steady_clock;
    Clock::time_point previous=Clock::now();
    std::array<double,13> phases{};
    std::array<uint64_t,13> visits{};
    uint64_t bits=14695981039346656037ull;
    void state(d::State s) override {
        const auto now=Clock::now();
        auto i=static_cast<uint8_t>(s.site);
        phases.at(i)+=std::chrono::duration<double,std::milli>(now-previous).count();
        ++visits.at(i);
        // Trace identity only when explicitly selected; not included in phase timings.
        previous=Clock::now();
    }
    void distribution(q::Word,q::Word,q::Word,std::span<const double>) override {}
};

int main(int argc,char** argv) {
    if (argc!=5 || std::string_view(argv[3])!="1") return 2;
    const auto window=std::stoull(argv[2])<<20;
    const auto workers=static_cast<q::Word>(std::stoul(argv[3]));
    auto store=w::Store::open(argv[1],{window,workers});
    if (!store || !store->catalog()) return 3;
    auto vocabulary=b::load(*store->catalog());
    if (!vocabulary) return 4;
    auto input=b::encode_chat(*store->catalog(),**vocabulary,"2 + 2 =","Answer briefly.");
    if (!input || input->size()!=21) return 5;
    Probe probe;
    const auto start=Probe::Clock::now();
    const auto start_cpu=std::clock();
    auto result=d::observe(*store,*input,{1,128ULL<<20,1ULL<<40,q::Method::ordered},{},&probe);
    const auto ended=Probe::Clock::now();
    const auto cpu=std::clock()-start_cpu;
    if (!result || result->ids.size()!=1 || result->ids[0]!=19 || result->stats.prefill!=21) return 6;
    auto rendered=(*vocabulary)->render(result->ids,false);
    if (!rendered || *rendered!="4" || !store->verify()) return 7;
    for (float v : result->logits) {
        probe.bits^=std::bit_cast<uint32_t>(v);
        probe.bits*=1099511628211ull;
    }
    constexpr std::array names{
        "previous_to_hidden","attention_norm","QKV_plus_biases","Q_trace","K_trace",
        "RoPE","K_RoPE_trace","attention_KV","attention_output_residual","FFN_norm",
        "gate_up", "gate_trace","activation_down_residual"
    };
    double sum=0;
    for (size_t j=0;j<names.size();++j) {
        sum+=probe.phases[j];
        std::cout << names[j] << " " << std::fixed << std::setprecision(3) << probe.phases[j]
                  << " n=" << probe.visits[j] << '\n';
    }
    std::ofstream out(argv[4],std::ios::binary);
    out.write(reinterpret_cast<const char*>(result->logits.data()),result->logits.size()*sizeof(float));
    if (!out) return 8;
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF,&usage)!=0) return 9;
    const auto stats=store->stats();
    std::cout << "validated_total_ms " << std::chrono::duration<double,std::milli>(ended-start).count()
              << " cpu_ms " << 1000.*cpu/CLOCKS_PER_SEC << " unaccounted_after_last_phase_ms "
              << std::chrono::duration<double,std::milli>(ended-start).count()-sum
              << " workers " << workers << " rss_peak_kib " << usage.ru_maxrss
              << " peak_bytes " << stats.peak << " live_bytes " << stats.live
              << " kv_rows " << result->stats.kv_rows << " history " << result->stats.history
              << " work_bytes " << result->budget.work_bytes
              << " result=4 id=19 prefill=21 logits_fnv64=" << std::hex << probe.bits << '\n';
}

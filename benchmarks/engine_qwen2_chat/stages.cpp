// Diagnostic only. No timing is reported as a public CLI result.
#include "titan/qcpu.hpp"
#include "titan/qwen2_chat.hpp"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>

namespace q=titan::qwen2::v1;
namespace c=titan::qcpu::v1;
namespace w=titan::weights::v1;
namespace {
struct Timer {
    using Clock=std::chrono::steady_clock;
    Clock::time_point wall=Clock::now();
    std::clock_t cpu=std::clock();
    void stage(const char* label) noexcept {
        const auto next=Clock::now();
        const auto ticks=std::clock();
        std::cout << label << " " << std::fixed << std::setprecision(3)
                  << std::chrono::duration<double,std::milli>(next-wall).count() << " "
                  << 1000.*static_cast<double>(ticks-cpu)/CLOCKS_PER_SEC << '\n';
        wall=next;cpu=ticks;
    }
};
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    Timer timer;
    auto store=w::Store::open(argv[1],{1048576,1});
    if (!store || !store->catalog()) return 3;
    timer.stage("catalog_and_open");
    auto vocabulary=q::load(*store->catalog());
    if (!vocabulary) return 4;
    timer.stage("vocabulary_load");
    auto ids=q::encode_chat(*store->catalog(),**vocabulary,"2 + 2 =","Answer briefly.");
    if (!ids || ids->size()!=21) return 5;
    timer.stage("template_and_bpe");
    auto result=c::run(*store,*ids,{1,134217728,422782464,c::Method::ordered});
    if (!result || result->ids.size()!=1 || result->ids.front()!=19) return 6;
    timer.stage("decoder_and_verification");
    auto text=(*vocabulary)->render(result->ids,false);
    if (!text || *text!="4" || !store->verify()) return 7;
    timer.stage("render_and_verification");
}

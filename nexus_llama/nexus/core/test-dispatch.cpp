#include "dispatch.hpp"
#include "transport.hpp"
#include <cstdio>
#define CHECK(v) do { if (!(v)) { std::fprintf(stderr, "failed: %s\n", #v); return 1; } } while (0)
template<class F> bool rejects(F f) {
    try { f(); return false; } catch (const std::invalid_argument &) { return true; }
}
int main() {
    using namespace nx;
    using namespace nx::dispatch;
    const std::vector<Device> cpu={{"CPU","CPU",false,false}};
    const std::vector<Device> both={{"CPU","CPU",false,false},{"CUDA0","CUDA",false,true},
                                    {"Vulkan0","Vulkan",true,true}};
    Transport control;
    for (int i=0;i<8;++i) {
        const auto band=control.choose();
        control.observe(band?40.0:100.0);
    }
    CHECK(control.use_bands && control.probes==8 && control.band_steps==4 && control.rounds==1);
    for (int i=0;i<64;++i) {CHECK(control.choose());control.observe(40.0);}
    for (int i=0;i<8;++i) {const auto band=control.choose();control.observe(band?120.0:60.0);}
    CHECK(!control.use_bands && control.rounds==2 && control.next_test==control.steps+192);
    for (int i=0;i<32;++i) {CHECK(!control.choose(i==0));control.observe(70);}
    CHECK(control.guarded==32);
    Transport noisy;
    for (int i=0;i<8;++i) {
        const auto band=noisy.choose();noisy.observe(band?(i<4?20.0:110.0):100.0);
    }
    CHECK(!noisy.use_bands);
    auto reg=Registry::standard();
    for (const auto & family:reg.list().at("families").get<std::map<std::string,std::vector<std::string>>>())
        for (const auto & name:family.second) CHECK(llama_arch_from_string(name)!=LLM_ARCH_UNKNOWN);
    Model m; m.kind="model"; m.arch="bloom";m.context=1024;m.bytes=4096*MiB;
    CHECK(reg.choose(m,"auto").name=="generic");
    CHECK(rejects([&] {reg.choose(m,"gpt");}));
    reg.add({"lab",{"bloom"},Plan::transformer});
    CHECK(reg.choose(m,"auto").name=="lab");
    CHECK(rejects([&] { reg.add({"oops",{"bloom"},Plan::transformer}); }));
    CHECK(rejects([&] { reg.add({"lab",{"new"},Plan::transformer}); }));
    CHECK(rejects([&] { reg.add({"generic",{"foo"},Plan::plain}); }));
    Config base; base.variant="auto";
    auto c=base;
    CHECK(nx::dispatch::apply(c,m,cpu,reg)["variant"]=="lab" && c.top1 && c.ctx==1024);
    m.arch="gpt2"; c=base; c.gpu_mib=1024;
    CHECK(nx::dispatch::apply(c,m,cpu)["variant"]=="gpt" && !c.gpu_mib && c.top1);
    c.gpu_mib=1024;c.device="Vulkan0";
    CHECK(rejects([&] { nx::dispatch::apply(c,m,cpu); }));
    m.arch="qwen4exp"; m.experts=256; m.used=8; m.quantized=true;
    m.flags=NX_ARCH_HYBRID; m.output="q6_K"; c=base;c.gpu_mib=3328;
    CHECK(nx::dispatch::apply(c,m,both)["variant"]=="qwen4");
    CHECK(c.device=="Vulkan0" && c.expert_split && c.top1 && c.vk_tile_head && !c.repack);
    c=base; c.gpu_mib=3328; c.gpu_layers=4;
    nx::dispatch::apply(c,m,both);
    CHECK(!c.expert_split && !c.vk_tile_head && c.gpu_layers==4);
    c=base; c.gpu_mib=3328; m.output="q4_K";nx::dispatch::apply(c,m,both);
    CHECK(!c.vk_tile_head);
    c=base; c.gpu_mib=3328;c.device="CUDA0";nx::dispatch::apply(c,m,both);
    CHECK(!c.top1 && !c.vk_tile_head);
    c=base; c.draft=4;
    CHECK(rejects([&] { nx::dispatch::apply(c,m,cpu); }));
    m.arch="mamba";m.flags=NX_ARCH_RECURRENT;CHECK(reg.choose(m,"auto").name=="state");
    m.arch="deepseek2";m.flags=0;CHECK(reg.choose(m,"auto").name=="moe");
    m.arch="llama"; m.experts=m.used=0; m.context=128;m.bytes=20*MiB;
    c=base;nx::dispatch::apply(c,m,cpu);CHECK(c.ctx==128 && c.threads==2);
    c=base;c.threads_explicit=true;nx::dispatch::apply(c,m,cpu);CHECK(c.threads==4);
    // A recognized family alone cannot select a CPU microkernel. Test
    // both missing shapes and a backend without the required ISA.
    Device testcpu;testcpu.name=testcpu.backend="CPU";testcpu.stripes=true;
    testcpu.isa="x86-avx2";
    c=base; m.histogram={{"iq2_xxs",100}};m.file_type=15;
    auto dflt=nx::dispatch::apply(c,m,{testcpu});
    CHECK(c.cpu_stripes=="off" && dflt["eligible_matvec_tensors"]==0);
    c=base;c.threads=1;m.histogram={{"q5_K",4096}};m.row_counts={1024,63};
    auto custom=nx::dispatch::apply(c,m,{testcpu});
    CHECK(c.cpu_stripes=="on" && custom["cpu_kernel_build"]=="x86-avx2");
    c=base;c.threads=1;testcpu.isa="portable-backend";nx::dispatch::apply(c,m,{testcpu});
    CHECK(c.cpu_stripes=="off");
    Model f;f.kind="model";f.arch="qwen2";f.bytes=512*MiB;
    f.f16_matrices=20;f.histogram={{"f16",1000},{"f32",16}};
    c=base;c.float_only=true;
    CHECK(rejects([&]{ nx::dispatch::apply(c,f,cpu); }));
    c.k_cache=c.v_cache="f32";
    auto fallback_fp=c;
    CHECK(nx::dispatch::apply(fallback_fp,f,cpu)["fp_lane"]=="stock");
    fallback_fp=c;fallback_fp.fp_lane="fused";
    CHECK(rejects([&]{ nx::dispatch::apply(fallback_fp,f,cpu); }));
    auto dev=testcpu;dev.isa="x86-avx2";dev.fp_rows=2;
    auto tuned=c;
    CHECK(nx::dispatch::apply(tuned,f,{dev})["fp_lane"]=="prefetch");
    auto gpu=c;gpu.gpu_mib=512;
    CHECK(rejects([&]{ nx::dispatch::apply(gpu,f,both); }));
    for (const auto * bad:{"q5_0","q5_K","q8_0","bf16","i8"}) {
        auto wrong=f;
        wrong.histogram[bad]=32;
        CHECK(rejects([&]{ nx::dispatch::apply(c,wrong,{dev}); }));
    }
    auto strict=base; strict.weight_only="fused";strict.repack=false;
    strict.k_cache=strict.v_cache="f32";strict.cpu_stripes="off";
    Model stored=f; stored.arch="qwen4exp";stored.experts=256;stored.used=8;stored.quantized=true;
    stored.flags=NX_ARCH_HYBRID;stored.f16_matrices=0;
    stored.histogram={{"q5_K",10},{"q4_K",8},{"q5_1",8},{"q6_K",7},{"q8_0",7},{"f32",5},{"bf16",2}};
    CHECK(rejects([&]{ nx::dispatch::apply(strict,stored,{dev}); }));
    dev.weight_mode=2;
    auto supported=strict;
    CHECK(nx::dispatch::apply(supported,stored,{dev})["weight_only"]=="fused");
    CHECK(supported.cpu_stripes=="off" && !supported.repack);
    CHECK(supported.map_policy=="demand");
    auto legacy=strict; legacy.map_policy="legacy";
    CHECK(nx::dispatch::apply(legacy,stored,{dev})["map_policy"]=="legacy");
    legacy.expert_window_mib=128;
    CHECK(rejects([&]{nx::dispatch::apply(legacy,stored,{dev});}));
    auto views=strict; views.expert_window_mib=512;
    CHECK(nx::dispatch::apply(views,stored,{dev})["expert_window_mib"]==512 && views.map_policy=="demand");
    CHECK(rejects([&]{nx::dispatch::apply(views,f,{dev});}));
    auto portable=strict;dev.weight_mode=1;
    CHECK(nx::dispatch::apply(portable,stored,{dev})["weight_only"]=="reference");
    auto unsupported=stored;unsupported.histogram["q3_K"]=1;
    CHECK(rejects([&]{nx::dispatch::apply(strict,unsupported,{dev});}));
    m.complete=false;c=base;CHECK(rejects([&]{ nx::dispatch::apply(c,m,cpu); }));
    c.diagnose=true;nx::dispatch::apply(c,m,cpu);
    for(const auto & bad:{"bert","no_such_family","clip","t5","gemma4-assistant"}) {
        m.arch=bad; CHECK(rejects([&]{reg.choose(m,"generic");}));
    }
    m.arch="gpt2";m.flags=NX_ARCH_DIFFUSION;
    CHECK(rejects([&]{reg.choose(m,"auto");}));
    m.flags=0;m.causal=false;CHECK(rejects([&]{reg.choose(m,"auto");}));
    return 0;
}

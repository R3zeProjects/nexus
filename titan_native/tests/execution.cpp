#include "nexus_next/rows_threshold.hpp"
#include "nexus_next/rows_blocks.hpp"
#include "assertions.hpp"
#include <algorithm>
#include <array>
#include <barrier>
#include <limits>
#include <thread>

namespace {
using namespace nexus::next::v1;
using A=Planner<RowsThreshold>;
using B=Planner<RowsBlocks>;
using C=ProfileCode;
using Mode=WeightMode;
using R=RoutePlan;
constexpr CachePair precise{CacheType::f32,CacheType::f32};
constexpr ExecutionDevice gpu{{},true,false,false};
constexpr ExecutionDevice vk{{},true,true,true};
constexpr CpuTraits tuned{true,"x86-avx2",4,2};
constexpr MiB mb(Count size) { return MiB{size}; }
constexpr Bytes bytes(Count n) { return Bytes{n}; }
constexpr Count block=units_per_mib;
struct BadVersion {
    static constexpr int version = 2;
    static ExecutionResult resolve(ExecutionRequest,const ExecutionModel&,ExecutionDevice);
};
struct BadArgs {
    static constexpr int version = 1;
    static ExecutionResult resolve(ExecutionRequest&,const ExecutionModel&,ExecutionDevice);
};
static_assert(!ExecutionV1<BadVersion> && !ExecutionV1<BadArgs> && !ExecutionV1<RowsBlocks>);
static_assert(!ExecutionMode<int> && !RowCountV1<BadVersion>);
static_assert(ExecutionV1<A> && ExecutionV1<B>);

struct Fixture final {
    std::map<std::string,Count> histogram{{"f32",32}};
    std::array<Signed,3> rows{16,31,32};
    ExecutionRequest q{};
    ExecutionDevice device{tuned};
    ExecutionModel m{{R::transformer},{bytes(64*block)},histogram,{},{}};
    Fixture() = default;
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    void strict() {
        q.precision={Mode::fused,precise,Residual::baseline,false,false};
        q.cpu.stripes=Stripes::off;
        q.cpu.pool=true;
    }
    void moe() { m.data.experts={64,2}; m.family.plan=R::routed; }
    ExecutionResult resolve() const {
        const auto saved=q;
        auto a=plan_execution<A>(q,m,device);
        auto b=plan_execution<B>(q,m,device);
        CHECK(a==b);
        CHECK(q==saved);
        return a;
    }
    ExecutionPlan ok() const {
        const auto result=resolve();
        CHECK(result);
        return *result;
    }
    void fails(C code, const std::string& detail={}) const {
        const auto result=resolve();
        CHECK(!result && result.error()==ProfileFailure{code,detail});
    }
};
bool has(const ExecutionPlan& out, std::string_view label) {
    const auto notes=out.notes.view();
    return std::ranges::find(notes,label)!=notes.end();
}
template<ExecutionMode T> void modes() {
    for (std::size_t n=0; n<mode_labels<T>.size(); ++n) {
        const auto name=mode_labels<T>[n];
        CHECK(read_mode<T>(name)==static_cast<T>(n));
        CHECK(mode_name(static_cast<T>(n))==name);
    }
    for (const auto* bad : {"", "auto ", "AUTO", "x", "0"}) CHECK(!read_mode<T>(bad));
    CHECK(mode_name(static_cast<T>(255)).empty());
}
void contract() {
    modes<WeightMode>(); modes<CacheType>(); modes<Residual>(); modes<FpLane>();
    modes<Stripes>(); modes<MapPolicy>(); modes<DensePolicy>(); modes<DecodePolicy>();
    Fixture f;
    for (int bad : {-1,0,513,std::numeric_limits<int>::max()}) {
        f.q.cpu.threads=bad;
        f.fails(C::invalid_threads);
    }
    for (int valid : {1,512}) { f.q.cpu.threads=valid; CHECK(f.ok().effective.cpu.threads==valid); }
    f.q.windows.dense=static_cast<DensePolicy>(255);
    f.fails(C::invalid_profile);
    f.q.windows.dense=DensePolicy::legacy;
    f.m.family.plan=static_cast<R>(255);
    f.fails(C::invalid_profile);
    for (unsigned n=0; n<=static_cast<unsigned>(C::reason_limit); ++n)
        CHECK(reason(static_cast<C>(n))!="unknown_profile_error");
    Explanations notes;
    for (int i=0; i<32; ++i) notes.add("a");
    CHECK(!notes.overflowed() && notes.view().size()==32);
    notes.add("b");
    CHECK(notes.overflowed() && notes.view().back()=="a");
}
void float_only() {
    Fixture f;
    f.q.precision.float_only=true;
    f.histogram.clear();
    f.fails(C::float_storage);
    f.histogram={{"bf16",1},{"f32",1}};
    f.device=gpu;
    f.fails(C::float_storage);
    f.histogram={{"f16",1},{"f32",1}};
    f.fails(C::float_dense);
    f.device={tuned}; f.m.data.experts={4,1}; f.fails(C::float_dense);
    f.m.data.experts={}; f.m.family.stateful=true; f.fails(C::float_dense);
    f.m.family.stateful=false; f.fails(C::float_kv);
    f.q.precision.kv=precise;
    CHECK(has(f.ok(),"float_weights_f32_dense_cpu_and_f32_kv"));
    f.q.precision.float_only=false;
    for (CacheType type : {CacheType::f16,CacheType::q4_0,CacheType::q8_0}) {
        f.q.precision.kv={type,CacheType::f32}; f.fails(C::unpaired_f32);
        f.q.precision.kv={CacheType::f32,type}; f.fails(C::unpaired_f32);
        f.q.precision.kv={type,CacheType::f16};
        CHECK(f.ok().effective.precision.kv==f.q.precision.kv);
    }
}
void geometry() {
    Fixture f;
    f.m.data.complete=false; f.m.data.context=48;
    f.fails(C::truncated);
    f.q.generation.diagnose=true;
    auto plan=f.ok();
    CHECK(plan.effective.generation.frame==Geometry{48,48,32,0});
    CHECK(plan.notes.view().front()=="clamped_to_model_context");
    CHECK(plan.notes.view().back()=="metadata_only_incomplete_payload");
    f.q.generation.frame.draft=4; f.m.data.context=4; f.fails(C::invalid_draft);
    f.q.generation.frame.draft=3; CHECK(f.ok().effective.generation.frame==Geometry{4,4,4,3});
    f.q.generation.frame.micro=0; f.fails(C::invalid_frame);
}
void state() {
    Fixture f;
    f.m.family.stateful=true;
    const auto plan=f.ok();
    CHECK(plan.notes.view().front()=="stateful_no_unsafe_kv_trim");
    CHECK(plan.notes.view().back()=="no_speculative_state_slots");
    f.q.generation.frame.draft=1;
    f.fails(C::no_rollback);
    f.m.family.rollback=true;
    CHECK(!has(f.ok(),"no_speculative_state_slots"));
    f.q.gpu.split=true; f.device=vk;
    f.fails(C::split);
    f.m.family.qwen4exp=true; f.m.family.plan=R::qwen4;
    f.fails(C::split);
    f.m.data.experts={3,4}; f.fails(C::invalid_experts);
    f.m.data.experts={3,2}; CHECK(f.ok().effective.gpu.split);
}
void graph() {
    Fixture f;
    f.m.data.bytes=bytes(32*block-1);
    auto p=f.ok();
    CHECK(p.effective.cpu.threads==2 && p.effective.cpu.pool && p.effective.generation.graph);
    f.q.cpu.threads=1; CHECK(f.ok().effective.cpu.threads==1);
    f.q.cpu.threads=13; f.q.cpu.explicit_threads=true;
    CHECK(f.ok().effective.cpu.threads==13);
    f.q.cpu.explicit_threads=false; f.m.data.bytes=bytes(32*block);
    CHECK(f.ok().effective.cpu.threads==13);
    f.m.data.bytes=bytes(10); f.device=vk;
    CHECK(f.ok().effective.generation.graph && f.ok().effective.cpu.threads==13);
    f.q.generation.stock=true; CHECK(!f.ok().effective.generation.graph);
    f.q.generation.graph=true; f.fails(C::incompatible_samplers);
    f.q.generation.stock=false; f.device=gpu; f.fails(C::top1);
    f.q.generation.graph=false; CHECK(!f.ok().effective.generation.graph);
    f.m.family.plan=R::plain; f.device={tuned};
    p=f.ok();
    CHECK(!p.effective.cpu.pool && !p.effective.generation.graph && p.effective.cpu.threads==13);
    CHECK(has(p,"generic_backend_compatibility_not_certified"));
    f.m.family.plan=R::local_gpt;
    CHECK(has(f.ok(),"raw_prompt_no_chat_template"));
    f.m.family.chat=true;
    CHECK(!has(f.ok(),"raw_prompt_no_chat_template"));
}
void storage() {
    Fixture f; f.strict();
    const auto* key="iq2_xxs";
    for (const auto* kind : {"f32","f16","bf16","q4_0","q4_1","q5_0","q5_1","q8_0","q4_K","q5_K","q6_K"}) {
        f.histogram={{kind,42}};
        CHECK(f.ok().effective.precision.weights==Mode::fused);
    }
    f.histogram={{"q3_K",1},{key,2}};
    f.fails(C::weight_storage,key);
    const auto saved=f.resolve();
    f.histogram={{"f32",1}};
    CHECK(saved.error().detail==key && reason(saved.error().code)=="weight_only_unsupported_storage:");
    for (int unsupported : {0,-1}) {
        f.device.cpu.weight_mode=unsupported;
        f.fails(C::weight_native);
    }
    f.device=gpu; f.fails(C::weight_native);
    f.device={tuned}; f.q.precision.repack=true; f.fails(C::weight_native);
    f.q.precision.repack=false; f.q.precision.kv.v=CacheType::f16; f.fails(C::weight_native);
    f.q.precision.kv=precise; f.q.generation.frame.draft=2; f.fails(C::weight_native);
}
void strict_modes() {
    Fixture f; f.strict(); f.device.cpu.weight_mode=1;
    const auto p=f.ok();
    CHECK(p.effective.precision.weights==Mode::reference);
    CHECK(p.notes.view().front()=="no_simd_use_weight_only_reference");
    CHECK(has(p,"no_legacy_quantized_activation_fallback"));
    f.q.windows.decode=DecodePolicy::bands; f.fails(C::bands);
    f.q.windows.decode=DecodePolicy::legacy;
    for (const auto mode : {Residual::lean,Residual::repair}) {
        f.device.cpu.weight_mode=1; f.q.precision.residual=mode; f.fails(C::residual);
        f.device.cpu.weight_mode=2;
        CHECK(has(f.ok(),"experimental_approximate_split_swiglu"));
    }
    f.q.windows.decode=DecodePolicy::bands;
    CHECK(f.ok().effective.windows.decode==DecodePolicy::bands);
    f.q.windows.decode=DecodePolicy::legacy;
    f.q.precision.weights=Mode::reference; f.q.precision.residual=Residual::baseline;
    f.m.family.stateful=true;
    CHECK(has(f.ok(),"recurrent_backend_state_distinct_from_attention_kv"));
    CHECK(!has(f.ok(),"no_simd_use_weight_only_reference"));
}
void lanes() {
    Fixture f;
    CHECK(f.ok().effective.cpu.lane==FpLane::stock);
    f.m.layout.f16=true; f.histogram={{"f16",1},{"f32",1}};
    CHECK(f.ok().effective.cpu.lane==FpLane::prefetch);
    f.m.family.plan=R::plain;
    CHECK(f.ok().effective.cpu.lane==FpLane::stock);
    for (auto lane : {FpLane::prefetch,FpLane::fused}) {
        f.q.cpu.lane=lane;
        CHECK(f.ok().effective.cpu.pool);
        f.device=gpu; f.fails(C::float_lane);
        f.device={}; f.fails(C::float_lane);
        f.device={tuned}; f.histogram["bf16"]=1; f.fails(C::float_lane);
        f.histogram.erase("bf16"); f.m.layout.f16=false; f.fails(C::float_lane);
        f.m.layout.f16=true;
    }
    f.q.cpu.lane=FpLane::stock;
    CHECK(!has(f.ok(),"single_vector_fp16_f32_shared_activations"));
}
void row_boundaries() {
    Fixture f;
    f.q.cpu.explicit_threads=true;
    for (int n=1; n<=512; ++n) {
        const Signed t=16*n;
        const std::array<Signed,8> sample{std::numeric_limits<Signed>::min(),-1,0,t-1,t,t+1,
                                            t+15,std::numeric_limits<Signed>::max()};
        f.m.rows=sample;
        f.q.cpu.threads=n;
        CHECK(f.ok().candidates==4);
        f.m.rows={};
    }
    for (int n : {std::numeric_limits<int>::min(),0,513,std::numeric_limits<int>::max()}) {
        CHECK(RowsBlocks::count(f.rows,n)==0 && RowsThreshold::count(f.rows,n)==0);
    }
}
void stripes() {
    Fixture f; f.m.rows=f.rows;
    f.q.cpu.threads=1;
    f.histogram={{"q5_K",1}};
    CHECK(f.ok().effective.cpu.stripes==Stripes::on);
    CHECK(has(f.ok(),"no_vnni_use_avx2_scale_unpack_and_regular_row_dots"));
    f.device.cpu.isa="x86-avx512-vnni";
    CHECK(f.ok().effective.cpu.stripes==Stripes::on);
    f.q.cpu.threads=2;
    CHECK(f.ok().effective.cpu.stripes==Stripes::off && f.ok().candidates==1);
    f.q.cpu.threads=1;
    for (const auto* key : {"q4_0","q5_0","q8_0"}) {
        f.histogram[key]=1;
        CHECK(f.ok().effective.cpu.stripes==Stripes::off);
        CHECK(has(f.ok(),"dynamic_chunks_for_mixed_or_multithreaded_decode"));
        f.histogram.erase(key);
    }
    f.device.cpu.isa="other"; f.m.layout.excluded=true;
    CHECK(f.ok().effective.cpu.stripes==Stripes::off);
    CHECK(has(f.ok(),"other_quantized_shapes_use_backend"));
    f.device.cpu.stripes=false;
    f.q.cpu.stripes=Stripes::on; f.fails(C::no_stripes);
    f.q.cpu.stripes=Stripes::adaptive; f.fails(C::no_stripes);
    f.device={tuned};
    CHECK(has(f.ok(),"feedback_controlled_cpu_row_transport"));
    f.q.generation.frame.draft=1; f.fails(C::adaptive);
    f.q.generation.frame.draft=0; f.device.gpu=true; f.fails(C::adaptive);
    f.device.gpu=false; f.m.rows={}; f.fails(C::adaptive);
}
void graphics() {
    Fixture f;
    f.device=vk; f.m.data.quantized=true;
    for (const auto* type : {"q8_0","q5_K","q6_K"}) {
        f.m.layout.output=type;
        CHECK(f.ok().effective.gpu.tile);
    }
    f.m.layout.output="q4_K"; CHECK(!f.ok().effective.gpu.tile);
    f.m.layout.output="q6_K"; f.m.family.plan=R::plain;
    CHECK(!f.ok().effective.gpu.tile);
    f.m.family={R::qwen4,true,true,true,true}; f.m.data.experts={256,8};
    auto p=f.ok();
    CHECK(p.effective.gpu.split && p.effective.gpu.tile && !p.effective.precision.repack);
    f.q.gpu.explicit_layers=true; p=f.ok();
    CHECK(!p.effective.gpu.split && !p.effective.gpu.tile && p.effective.precision.repack);
    f.q.gpu.explicit_layers=false; f.device=gpu;
    CHECK(f.ok().effective.gpu.split && !f.ok().effective.gpu.tile);
    f.q.gpu.needs_vulkan=true; f.fails(C::vk_unavailable);
    f.device=vk; f.device.tiled=false;
    CHECK(!f.ok().effective.gpu.tile);
    f.q.gpu.tile=true; f.fails(C::vk_head);
    f.device={tuned}; f.fails(C::vk_unavailable);
}
void expert() {
    Fixture f; f.strict();
    f.q.windows.caps.expert=mb(8);
    f.fails(C::expert_window);
    for (std::uint32_t count : {1U,4096U}) {
        f.m.data.experts={count,1};
        CHECK(f.ok().effective.windows.mapping==MapPolicy::demand);
    }
    f.m.data.experts={4097,1}; f.fails(C::expert_window);
    f.m.data.experts={3,0}; f.fails(C::expert_window);
    f.moe(); f.q.windows.mapping=MapPolicy::legacy; f.fails(C::expert_window);
    f.q.windows.mapping=MapPolicy::automatic;
    f.q.windows.caps.working=mb(8); f.fails(C::expert_reserve);
    f.q.windows.caps.working=mb(9);
    CHECK(has(f.ok(),"bound_selected_expert_views_not_os_cache"));
    f.q.precision.weights=Mode::off; f.fails(C::expert_window);
}
void dense() {
    Fixture f; f.strict();
    auto& w=f.q.windows;
    w.dense=DensePolicy::anchor; f.fails(C::anchor);
    w.caps.dense=mb(12);
    CHECK(has(f.ok(),"soft_retain_dominant_dense_view"));
    w.mapping=MapPolicy::legacy; f.fails(C::dense_window);
    w.mapping=MapPolicy::automatic;
    w.caps.working=mb(12); f.fails(C::dense_reserve);
    f.moe(); w.caps.expert=mb(4);
    w.caps.working=mb(16); f.fails(C::dense_reserve);
    w.caps.working=mb(17); CHECK(f.ok().effective.windows.mapping==MapPolicy::demand);
    w.caps.working=mb(std::numeric_limits<Count>::max()); f.fails(C::invalid_windows);
    w.caps.working=mb(0); w.caps.expert=mb(0);
    w.caps.dense=mb(1048576); CHECK(f.ok().effective.windows.mapping==MapPolicy::demand);
    w.caps.dense=mb(1048577); f.fails(C::invalid_windows);
    w.caps.dense=mb(1); f.q.precision.weights=Mode::off; f.fails(C::dense_window);
}
void mapping() {
    Fixture f; f.strict(); f.moe();
    const auto strategy=[&] { return f.ok().effective.windows.mapping; };
    for (Count n : {4096*block-1,4096*block,4096*block+1}) {
        f.m.data.bytes=bytes(n);
        CHECK(strategy()==(n>=4096*block ? MapPolicy::demand : MapPolicy::legacy));
    }
    f.m.data.experts={}; f.m.family.plan=R::transformer;
    f.q.windows.caps.working=mb(88);
    for (Count n : {88*block-1,88*block,88*block+1}) {
        f.m.data.bytes=bytes(n);
        CHECK(strategy()==(n>88*block ? MapPolicy::demand : MapPolicy::legacy));
    }
    f.q.windows.caps.working=mb(0); f.m.family.qwen4exp=true;
    CHECK(strategy()==MapPolicy::demand);
    f.q.windows.mapping=MapPolicy::legacy; CHECK(strategy()==MapPolicy::legacy);
    f.q.windows.mapping=MapPolicy::automatic; f.q.precision.weights=Mode::off;
    CHECK(strategy()==MapPolicy::legacy);
    f.q.windows.mapping=MapPolicy::demand; CHECK(strategy()==MapPolicy::demand);
}
void sequence() {
    Fixture f; f.strict(); f.device.cpu.weight_mode=1;
    f.m.family={R::qwen4,true,true,true,true}; f.m.data.experts={32,4};
    f.m.data.bytes=bytes(7); f.m.data.complete=false; f.m.data.context=48;
    f.q.windows.caps={mb(4),mb(3),mb(8)};
    f.q.windows.dense=DensePolicy::anchor; f.q.generation.diagnose=true;
    constexpr auto expected=std::to_array<std::string_view>({
        "clamped_to_model_context","stateful_no_unsafe_kv_trim","small_cpu_model_reduce_barriers",
        "no_simd_use_weight_only_reference","original_weight_codes_float32_activation_float32_kv",
        "no_legacy_quantized_activation_fallback","recurrent_backend_state_distinct_from_attention_kv",
        "skip_whole_mapping_prefetch","bound_encoded_dense_views_not_os_cache","soft_retain_dominant_dense_view",
        "bound_selected_expert_views_not_os_cache","routed_model_keep_expert_cache_explicit",
        "no_speculative_state_slots","metadata_only_incomplete_payload"});
    const auto initial=f.ok();
    CHECK(std::ranges::equal(initial.notes.view(),expected));
    CHECK(f.ok()==initial);
    f.q.windows.caps.working=mb(7); f.fails(C::dense_reserve);
    f.q.windows.caps.working=mb(8); CHECK(f.ok()==initial);
}
void parallel() {
    Fixture f; f.strict(); f.moe();
    f.m.rows=f.rows; f.q.cpu.threads=1; f.q.windows.caps.expert=mb(8);
    const auto reference=f.resolve();
    CHECK(reference);
    constexpr std::size_t parallelism=8;
    std::barrier<> gate{static_cast<std::ptrdiff_t>(parallelism)};
    std::array<unsigned,parallelism> hits{};
    {
        std::array<std::jthread,parallelism> workers;
        for (std::size_t i=0; i<parallelism; ++i) workers[i]=std::jthread([&,i]{
            gate.arrive_and_wait();
            for (int j=0; j<1000; ++j) {
                const auto p= i%2 ? plan_execution<A>(f.q,f.m,f.device) : plan_execution<B>(f.q,f.m,f.device);
                if (p==reference) ++hits[i];
            }
        });
    }
    for (auto n : hits) CHECK(n==1000);
    CHECK(f.resolve()==reference);
}
void run(int id) {
    constexpr std::array<void(*)(),16> groups{contract,float_only,geometry,state,graph,storage,strict_modes,
        lanes,row_boundaries,stripes,graphics,expert,dense,mapping,sequence,parallel};
    groups.at(static_cast<std::size_t>(id-1))();
}
} // namespace
int main(int argc, char** argv) { return test::run(argc,argv,16,run); }

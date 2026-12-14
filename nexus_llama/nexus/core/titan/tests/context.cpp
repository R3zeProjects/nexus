#include "nexus_next/capacity_mask.hpp"
#include "nexus_next/capacity_blocks.hpp"
#include "assertions.hpp"
#include <array>
#include <barrier>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
using namespace nexus::next::v1;
using E=ContextFault;
using C=CacheType;
using A=CapacityMask;
using B=CapacityBlocks;
constexpr Bytes b(Count n) { return Bytes{n}; }
constexpr MiB mb(Count n) { return MiB{n}; }
constexpr CachePair exact{C::f32,C::f32};
constexpr Count top=std::numeric_limits<Count>::max();
ContextRequest strict(PageMode mode=PageMode::automatic) {
    ContextRequest q;
    q.mode.strict=true; q.kv={exact,mode};
    return q;
}
ContextResult<ContextPlan> both(ContextRequest q) {
    auto answer=plan_context<A>(q);
    CHECK(answer==plan_context<B>(q));
    return answer;
}
struct Slot final {
    static constexpr int version=1;
    using State=PageStats;
    static inline thread_local State* current=nullptr;
    static State* exchange(State* next) noexcept { return std::exchange(current,next); }
};
using Guard=PageScope<Slot>;
enum class Issue { ok, empty, vk, begin_throw, observation_throw, verification_throw, bad_shape,
                   no_pages, bad_pages, no_control, no_observation };
struct Counters { unsigned create{},observe{},verify{},release{}; };
template<int Kind>
struct Provider {
    static constexpr int version=1;
    struct Resource { ContextPlan plan; Counters* counters; };
    Counters& counters;
    Issue issue=Issue::ok;
    ContextResult<Resource*> create(const ContextPlan& plan,PageStats& pages) {
        ++counters.create;
        Guard inner{plan.pages.active ? &pages : nullptr};
        if (issue==Issue::begin_throw) throw std::runtime_error("create");
        if (issue==Issue::empty) return nullptr;
        if (issue==Issue::vk) return std::unexpected(E::vk_rejected);
        if (plan.pages.active && issue!=Issue::no_pages) pages={b(1024),{},1,1};
        if (issue==Issue::bad_pages) pages.fallback=b(8);
        return new Resource{plan,&counters};
    }
    ContextResult<ContextActual> observe(Resource* value) {
        ++counters.observe;
        if (issue==Issue::observation_throw) throw std::runtime_error("observe");
        if (issue==Issue::no_observation) return std::unexpected(E::mismatch);
        const auto& plan=value->plan;
        const auto& frame=plan.input.frame;
        const auto extent=plan.shape.capacity;
        return ContextActual{{extent,extent,static_cast<std::uint32_t>(frame.batch),
            static_cast<std::uint32_t>(frame.micro),issue==Issue::bad_shape ? 2U : 1U},
            plan.input.threads,plan.shape.rollback};
    }
    ContextResult<void> verify(Resource*) {
        ++counters.verify;
        if (issue==Issue::verification_throw) throw std::runtime_error("verify");
        if (issue==Issue::no_control) return std::unexpected(E::control);
        return {};
    }
    static void release(Resource* value) noexcept { ++value->counters->release; delete value; }
};
using Owner=ContextOwner<Provider<0>>;
struct BadRelease : Provider<0> { static void release(Resource*); };
struct OldProvider : Provider<0> { static constexpr int version=0; };
struct WrongType { static constexpr int version=1; static int round(int); };
template<std::uint32_t N> struct Constant {
    static constexpr int version=1;
    static std::uint32_t round(std::uint32_t) noexcept { return N; }
};
static_assert(ContextProviderV1<Provider<0>> && ContextProviderV1<Provider<1>>);
static_assert(!ContextProviderV1<BadRelease> && !ContextProviderV1<OldProvider>);
static_assert(CapacityV1<A> && CapacityV1<B> && !CapacityV1<WrongType> && ScopeV1<Slot>);
static_assert(!std::is_copy_constructible_v<Owner> && !std::is_copy_assignable_v<Owner>);
static_assert(std::is_nothrow_move_constructible_v<Owner> && std::is_nothrow_move_assignable_v<Owner>);
static_assert(!std::is_copy_constructible_v<Guard> && !std::is_move_constructible_v<Guard>);
void contract() {
    CHECK(!std::is_same_v<Provider<0>::Resource,Provider<1>::Resource>);
    for (unsigned i=0; i<=static_cast<unsigned>(E::control); ++i) {
        auto label=context_reason(static_cast<E>(i));
        CHECK(!label.empty() && label!="unknown_context_error");
        for (unsigned j=0; j<i; ++j) CHECK(context_reason(static_cast<E>(j))!=label);
    }
}
void extents() {
    for (std::uint32_t n=1; n<=1048576; ++n) {
        const auto target=n+(256U-n%256U)%256U;
        CHECK(A::round(n)==target && B::round(n)==target);
    }
    for (int n : {1,48,255,256,257,1048576}) {
        ContextRequest q;
        q.frame={n,1,1,0};
        const auto decision=both(q);
        CHECK(decision && decision->shape.capacity==A::round(static_cast<std::uint32_t>(n)));
        CHECK(decision->input.frame.context==n && decision->shape.outputs==1);
    }
    CHECK(A::round(0)==0 && B::round(0)==0);
    CHECK(A::round(1048577)==0 && B::round(std::numeric_limits<std::uint32_t>::max())==0);
    CHECK(plan_context<Constant<0>>({}).error()==E::policy);
    CHECK(plan_context<Constant<257>>({}).error()==E::policy);
    CHECK(plan_context<Constant<512>>({}).error()==E::policy);
}
void bounds() {
    ContextRequest q;
    Counters seen;
    Provider<0> provider{seen};
    for (auto frame : std::to_array<Geometry>({{0,1,1,0},{-1,1,1,0},{1048577,1,1,0},{256,0,1,0},
        {256,257,1,0},{1048576,65537,1,0},{256,32,33,0},{256,32,0,0}})) {
        q.frame=frame;
        CHECK(both(q).error()==E::geometry && Owner::open<A>(q,provider).error()==E::geometry);
    }
    CHECK(!seen.create);
    q.frame={1048576,65536,65536,31};
    q.threads={512,1}; CHECK(both(q));
    q.threads={1,512}; CHECK(both(q));
    for (int bad : {-1,0,513,std::numeric_limits<int>::max()}) {
        q.threads={bad,1}; CHECK(both(q).error()==E::threads);
        q.threads={1,bad}; CHECK(both(q).error()==E::threads);
    }
    q={};
    for (int draft : {-1,16,32}) { q.frame.draft=draft; CHECK(both(q).error()==E::draft); }
    q.frame={512,64,32,32}; CHECK(both(q).error()==E::draft);
}
void pairs() {
    ContextRequest q;
    int accepted=0;
    for (auto k : {C::f16,C::f32,C::q8_0,C::q4_0}) for (auto v : {C::f16,C::f32,C::q8_0,C::q4_0}) {
        q.kv.pair={k,v};
        const auto decision=both(q);
        if ((k==C::f32)!=(v==C::f32)) {
            CHECK(decision.error()==E::unpaired);
        } else {
            CHECK(decision && decision->input.kv.pair==q.kv.pair);
            CHECK(decision->flash==(v==C::f16 ? FlashMode::automatic :
                    v==C::f32 ? FlashMode::disabled : FlashMode::enabled));
            ++accepted;
        }
    }
    CHECK(accepted==10);
    q.kv.pair={static_cast<C>(99),C::f16}; CHECK(both(q).error()==E::type);
    q.kv.pair={C::f16,static_cast<C>(99)}; CHECK(both(q).error()==E::type);
}
void precision() {
    auto q=strict();
    CHECK(both(q)->flash==FlashMode::disabled);
    q.mode.float_only=true; CHECK(both(q).error()==E::strict);
    q=strict(); q.mode.device=DeviceClass::vulkan; CHECK(both(q).error()==E::strict);
    q=strict(); q.frame.draft=1; CHECK(both(q).error()==E::strict);
    q=strict(); q.kv.pair={C::q4_0,C::q8_0}; CHECK(both(q).error()==E::strict_kv);
    q={}; q.mode.float_only=true; CHECK(both(q).error()==E::float_kv);
    q.kv.pair=exact; CHECK(both(q) && !both(q)->pages.active);
}
void dispatch() {
    ContextRequest q;
    q.mode.graph=true; CHECK(!both(q)->offload());
    q.mode.device=DeviceClass::vulkan; CHECK(both(q)->offload());
    q.mode.device=DeviceClass::other_gpu; CHECK(both(q).error()==E::top1);
    q.mode.graph=false; CHECK(both(q)->offload());
    q.mode.device=static_cast<DeviceClass>(99); CHECK(both(q).error()==E::device);
    q={}; q.experts={mb(1),5,true}; CHECK(both(q).error()==E::expert);
    q.mode.device=DeviceClass::vulkan;
    for (int percent : {0,1,50,100}) {
        q.experts.share=percent;
        CHECK(both(q)->expert_bytes==b(units_per_mib));
    }
    q.experts.size=mb(1048576);
    if constexpr (sizeof(std::size_t)>=8) CHECK(both(q)->expert_bytes==b(1048576*units_per_mib));
    else CHECK(both(q).error()==E::expert);
    q.experts.size=mb(1048577); CHECK(both(q).error()==E::expert);
    q.experts={mb(1),0,false}; CHECK(both(q).error()==E::expert);
    for (int n : {-1,101}) { q.experts={mb(1),n,true}; CHECK(both(q).error()==E::share); }
    q.experts={mb(0),25,true}; CHECK(both(q).error()==E::share);
}
void rollback() {
    ContextRequest q;
    for (bool state : {false,true}) for (int d : {0,1,31}) {
        q.mode.stateful=state;
        q.frame={512,64,32,d};
        const auto plan=both(q).value();
        CHECK(plan.shape.outputs==static_cast<unsigned>(d+1));
        CHECK(plan.shape.rollback==static_cast<unsigned>(state ? d : 0));
        ContextActual actual{{512,512,64,32,1},{1,1},plan.shape.rollback};
        CHECK(check_actual(plan,actual));
        actual.rollback=0; CHECK(check_actual(plan,actual));
        actual.rollback=2; CHECK(check_actual(plan,actual).error()==E::mismatch);
    }
}
void scope_policy() {
    for (auto mode : {PageMode::automatic,PageMode::eager,PageMode::demand}) {
        auto q=strict(mode);
        const auto plan=both(q);
        CHECK(plan && plan->pages==PagePolicy{mode!=PageMode::eager,mode==PageMode::demand,b(4194304)});
        q.mode.strict=false;
        if (mode==PageMode::demand) CHECK(both(q).error()==E::demand_mode);
        else CHECK(!both(q)->pages.active);
    }
    CHECK(both(strict(static_cast<PageMode>(200))).error()==E::pages);
}
void telemetry() {
    auto auto_mode=both(strict()).value();
    auto demand=both(strict(PageMode::demand)).value();
    auto eager=both(strict(PageMode::eager)).value();
    CHECK(check_pages(auto_mode,{}) && check_pages(eager,{}));
    CHECK(check_pages(auto_mode,{b(10),b(4),2,1}));
    CHECK(check_pages(auto_mode,{{},b(4),0,0}));
    CHECK(check_pages(demand,{b(10),{},2,1}));
    CHECK(check_pages(demand,{}).error()==E::demand_unavailable);
    CHECK(check_pages(demand,{b(10),b(4),2,1}).error()==E::demand_unavailable);
    CHECK(check_pages(eager,{{},b(1),0,0}).error()==E::telemetry);
    CHECK(check_pages(auto_mode,{b(top),{},1,1}));
    CHECK(check_pages(auto_mode,{b(top),b(1),1,0}).error()==E::overflow);
    for (auto input : std::to_array<PageStats>({{b(2),{},0,0},{{},{},1,0},{b(1),{},2,0},{b(6),{},1,2}}))
        CHECK(check_pages(auto_mode,input).error()==E::telemetry);
}
void observed() {
    auto plan=both({}).value();
    const ContextActual correct{{256,256,16,16,1},{1,1},0};
    CHECK(check_actual(plan,correct));
    for (int i=0; i<8; ++i) {
        auto bad=correct;
        switch (i) {
        case 0: --bad.shape.capacity; break;
        case 1: --bad.shape.per_sequence; break;
        case 2: --bad.shape.batch; break;
        case 3: --bad.shape.micro; break;
        case 4: ++bad.shape.sequences; break;
        case 5: ++bad.threads.token; break;
        case 6: ++bad.threads.batch; break;
        case 7: ++bad.rollback; break;
        }
        CHECK(check_actual(plan,bad).error()==E::mismatch);
    }
}
template<int Kind>
void replacement() {
    using P=Provider<Kind>;
    Counters counters;
    P provider{counters};
    {
        auto first=ContextOwner<P>::template open<A>(strict(),provider).value();
        auto second=ContextOwner<P>::template open<B>(strict(),provider).value();
        CHECK(first && second && first.get()!=second.get() && first.actual()==second.actual());
        auto* raw=second.get();
        first=std::move(second);
        CHECK(first.get()==raw && !second && second.pages()==PageStats{} && counters.release==1);
        auto third=std::move(first);
        CHECK(!first && third.pages().mapped==b(1024) && third.actual().shape.capacity==256);
        third.reset(); third.reset(); CHECK(!third && third.pages()==PageStats{} && counters.release==2);
        third=ContextOwner<P>::template open<A>(strict(),provider).value();
    }
    CHECK(counters.create==3 && counters.observe==3 && counters.verify==3 && counters.release==3);
}
void replacement_pair() { replacement<0>(); replacement<1>(); }
void failures() {
    for (auto [issue,expected] : std::to_array<std::pair<Issue,E>>({
        {Issue::empty,E::failed},{Issue::vk,E::vk_rejected},{Issue::no_pages,E::demand_unavailable},
        {Issue::bad_pages,E::demand_unavailable},{Issue::bad_shape,E::mismatch},
        {Issue::no_observation,E::mismatch},{Issue::no_control,E::control}})) {
        Counters counters;
        Provider<0> provider{counters,issue};
        const bool early=issue==Issue::empty || issue==Issue::vk;
        auto q=strict(early ? PageMode::automatic : PageMode::demand);
        CHECK(Owner::open<A>(q,provider).error()==expected);
        CHECK(counters.create==1 && counters.release==unsigned(!early));
        CHECK(counters.verify==unsigned(issue==Issue::no_control));
        CHECK(!Slot::current);
    }
    Counters counters;
    Provider<0> provider{counters,Issue::empty};
    CHECK(Owner::open<B>(strict(PageMode::demand),provider).error()==E::demand_unavailable);
    CHECK(!counters.release && !counters.observe && !counters.verify);
}
void exceptions() {
    for (Issue issue : {Issue::begin_throw,Issue::observation_throw,Issue::verification_throw}) {
        Counters counters;
        Provider<0> provider{counters,issue};
        bool caught=false;
        try { auto error=Owner::open<A>(strict(),provider); CHECK(!error); }
        catch (const std::runtime_error&) { caught=true; }
        CHECK(caught && !Slot::current && counters.create==1 && counters.release==unsigned(issue!=Issue::begin_throw));
        provider.issue=Issue::ok;
        CHECK(Owner::open<B>(strict(),provider) && !Slot::current);
        CHECK(counters.release==1+unsigned(issue!=Issue::begin_throw));
    }
}
void nested() {
    PageStats outer,inner;
    CHECK(!Slot::current);
    {
        Guard first{&outer};
        CHECK(Slot::current==&outer);
        {
            Guard disabled{nullptr};
            CHECK(!Slot::current);
        }
        CHECK(Slot::current==&outer);
        try {
            Guard second{&inner};
            CHECK(Slot::current==&inner);
            throw std::runtime_error("exit");
        } catch (const std::runtime_error&) {}
        CHECK(Slot::current==&outer);
    }
    CHECK(!Slot::current);
}
void parallel() {
    constexpr std::size_t n=8;
    std::barrier<> gate{static_cast<std::ptrdiff_t>(n)};
    std::array<unsigned,n> hits{};
    PageStats master;
    Guard top_level{&master};
    {
        std::array<std::jthread,n> workers;
        for (std::size_t i=0; i<n; ++i) workers[i]=std::jthread([&,i]{
            bool isolated=!Slot::current;
            PageStats outer;
            Counters counters;
            Provider<0> provider{counters};
            Guard frame{&outer};
            gate.arrive_and_wait();
            for (int j=0; j<256; ++j) {
                auto p=i%2 ? Owner::open<A>(strict(),provider) : Owner::open<B>(strict(),provider);
                if (isolated && p && p->pages().mapped==b(1024) && Slot::current==&outer) ++hits[i];
            }
            if (counters.release!=256 || counters.create!=256) hits[i]=0;
        });
    }
    for (auto good : hits) CHECK(good==256);
    CHECK(Slot::current==&master);
}
void run(int id) {
    constexpr std::array<void(*)(),15> tasks{contract,extents,bounds,pairs,precision,dispatch,rollback,
        scope_policy,telemetry,observed,replacement_pair,failures,exceptions,nested,parallel};
    tasks.at(static_cast<std::size_t>(id-1))();
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,15,run); }

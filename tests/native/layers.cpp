#include "nexus_next/tail_accumulated.hpp"
#include "nexus_next/tail_remaining.hpp"
#include "assertions.hpp"
#include <array>
#include <barrier>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace nexus::next::v1;
using A=TailRemaining;
using B=TailAccumulated;
using E=PlanFault;
using R=PayloadRole;
using Weights=std::span<const NamedWeight>;
constexpr Bytes b(Count n) { return Bytes{n}; }
constexpr Count top=std::numeric_limits<Count>::max();
constexpr std::array single{1.F};
constexpr std::array dual{0.5F,1.F};
constexpr std::array triple{0.F,0.5F,1.F};
constexpr std::array duplicated{0.5F,0.5F,1.F};
constexpr auto sample=std::to_array<NamedWeight>({
    {"blk.0.dense",b(5)},{"blk.0.ffn_gate_exps.weight",b(3)},
    {"blk.1.dense",b(3)},{"blk.1.ffn_up_exps.weight",b(6)},
    {"blk.2.dense",b(4)},{"blk.2.ffn_gate_up_exps.weight",b(2)},
    {"blk.2.ffn_down_exps.weight",b(5)},{"blk.3.extra",b(100)},{"output.weight",b(2)}});
LayerRequest request(Count cap=30,bool split=false) {
    return {{4,3,5},{true,split},single,b(cap)};
}
struct Callback final {
    int answer=0;
    int fail=-1;
    std::vector<std::pair<int,Count>> observed{};
    static int invoke(std::int32_t index,Count n,void* context) {
        auto& self=*static_cast<Callback*>(context);
        self.observed.emplace_back(index,n);
        if (index==self.fail) throw std::runtime_error("controlled_callback_error");
        return self.answer;
    }
    PlacementHook bind() noexcept { return {invoke,this}; }
};
struct Broken {
    static constexpr int version=2;
    static PlanResult<Cuts> choose(std::span<const LayerSlot>,TailRequest) noexcept;
};
struct Unchecked {
    static constexpr int version=1;
    static PlanResult<Cuts> choose(std::span<const LayerSlot>,TailRequest);
};
template<int First,int Pack>
struct Fixed {
    static constexpr int version=1;
    static PlanResult<Cuts> choose(std::span<const LayerSlot>,TailRequest) noexcept { return Cuts{First,Pack}; }
};
static_assert(TailV1<A> && TailV1<B> && TailV1<Fixed<3,3>>);
static_assert(!TailV1<Broken> && !TailV1<Unchecked>);
PlanResult<LayerPlan> both(const LayerRequest& q,Weights weights=sample) {
    auto answer=plan_layers<A>(q,weights);
    auto other=plan_layers<B>(q,weights);
    CHECK(answer==other);
    return answer;
}
void contract() {
    auto q=request();
    const auto a=both(q);
    CHECK(a && a->tail==Cuts{0,3} && a->used==b(30));
    auto alternate=plan_layers<Fixed<3,3>>(q,sample);
    CHECK(alternate && alternate->used==b(2) && alternate->tail==Cuts{3,3});
    CHECK(A::choose({}, {0,0,b(1),false}).error()==E::geometry);
    CHECK(B::choose({}, {0,0,b(1),false}).error()==E::geometry);
    CHECK(plan_reason(E::expert_geometry)=="invalid expert tensor geometry");
    CHECK(plan_reason(E::callback)=="layer_placement_callback_failed");
}
void names() {
    for (auto name : {"blk.0.ffn_up_exps.weight","blk.0.ffn_gate_exps.weight",
                      "blk.0.ffn_gate_up_exps.weight","blk.0.ffn_down_exps.weight"})
        CHECK(classify_weight(name,1)==WeightLabel{R::expert,0});
    for (auto name : {"blk.1.x","blk.1.ffn_up_exps.weight.extra","blk.1.ffn_down_exps.bias","blk.1.ffn_up_exps"})
        CHECK(classify_weight(name,2)==WeightLabel{R::layer,1});
    for (auto name : {"","blk.","blk.1","blk.a.x","blk.1x.a","blk.-1.x","blk.2.test",
                      "blk.999999999999999.x","output_head","token_embd.bias","per_layer_tok_embd.weight"})
        CHECK(classify_weight(name,2)==WeightLabel{});
    for (auto name : {"output.weight","output_norm.weight","output_hc_gamma.weight"})
        CHECK(classify_weight(name,2)==WeightLabel{R::output,2});
    CHECK(classify_weight("token_embd.weight",2)==WeightLabel{R::embedding,2});
    CHECK(classify_weight("blk.511.foo",512)==WeightLabel{R::layer,511});
}
void validation() {
    Callback obs;
    auto q=request();
    q.hook=obs.bind();
    for (auto counts : std::to_array<BlockCounts>({{-1,0,1},{513,512,1},{4,-1,1},{4,5,1},{4,3,-1}})) {
        q.count=counts;
        CHECK(both(q).error()==E::geometry);
    }
    q.count={4,3,5};
    q.mode.mtp=true;
    CHECK(both(q).error()==E::geometry);
    q.mode.mtp=false;
    const auto nan=std::numeric_limits<float>::quiet_NaN(),inf=std::numeric_limits<float>::infinity();
    for (const auto& points : {std::array{nan,1.F},std::array{0.F,inf},std::array{-0.1F,1.F},
             std::array{1.F,0.8F},std::array{0.1F,1.1F},std::array{0.1F,0.9F}}) {
        q.points=points;
        CHECK(both(q).error()==E::splits);
    }
    CHECK(obs.observed.empty());
    q=request();
    q.count={0,0,1};
    CHECK(both(q)->rows.size()==1 && both(q)->tail==Cuts{0,0});
    q.count={512,512,std::numeric_limits<int>::max()};
    CHECK(both(q)->rows.size()==513);
}
void accounting() {
    auto q=request(200);
    q.mode={}; q.count={1,1,2};
    auto values=std::to_array<NamedWeight>({{"token_embd.weight",b(7)},{"output_norm.bias",b(4)},
                                          {"output_hc_gamma",b(8)},{"blk.0.gate",b(2)},
                                          {"per_layer_tok_embd.weight",b(top)},{"output.weight",b(5)}});
    const auto tied=both(q,Weights{values}.first(5));
    const auto untied=both(q,values);
    CHECK(tied->rows.back().total==b(19) && tied->used==b(21));
    CHECK(untied->rows.back().total==b(17) && untied->used==b(19));
    std::ranges::reverse(values);
    CHECK(both(q,values)==untied);
    CHECK(both(q,Weights{values}.subspan(1))==tied);
}
void no_graphics() {
    auto q=request();
    q.points={}; q.ceiling.reset();
    const auto bare=both(q);
    CHECK(bare && bare->rows.empty() && !bare->tracked && bare->device(3)==-1 && !bare->used.count());
    q.ceiling=b(3);
    const auto cap=both(q);
    CHECK(cap && cap->tracked && cap->used==b(0) && !cap->tail);
    const std::vector<std::pair<int,Count>> expected{{0,8},{1,9},{2,11},{3,100},{4,2}};
    for (int answer : {0,1,2,-1}) {
        Callback obs{answer};
        q.hook=obs.bind();
        const auto result=plan_layers<A>(q,sample);
        CHECK(result && obs.observed==expected && result->used==b(0));
        for (const auto& row : result->rows) CHECK(row.device==-1);
    }
}
void boundaries() {
    LayerRequest q{{3,3,0},{},dual};
    auto order=[&](std::array<int,4> expected) {
        auto result=both(q);
        CHECK(result && !result->tracked && !result->tail);
        for (std::size_t i=0; i<expected.size(); ++i) CHECK(result->device(i)==expected[i]);
    };
    order({-1,-1,-1,-1});
    q.count.slots=1; order({-1,-1,-1,0});
    q.count.slots=2; order({-1,-1,0,1});
    q.count.slots=4; order({0,0,1,1});
    q.count.slots=600; order({0,0,1,1});
    q.points=triple; order({1,1,2,2});
    q.points=duplicated; order({0,0,2,2});
    q.mode.qwen4exp=true; q.ceiling=b(100);
    CHECK(!both(q)->tail); // нет специализированного маршрута для нескольких GPU
}
void generic() {
    auto q=request(5);
    q.mode={};
    const auto data=std::to_array<NamedWeight>({{"blk.0.big",b(6)},{"blk.2.small",b(3)},{"output.weight",b(2)}});
    auto p=both(q,data);
    CHECK(p && p->used==b(5) && !p->tail && p->device(0)==-1 && p->device(1)==-1);
    CHECK(p->device(2)==0 && p->device(3)==-1 && p->device(4)==0);
    q.ceiling=b(4);
    CHECK(both(q,data)->used==b(3) && both(q,data)->device(4)==-1);
    q.ceiling=b(6);
    CHECK(both(q,data)->used==b(6) && both(q,data)->device(0)==0 && both(q,data)->device(4)==-1);
    q.ceiling=b(0);
    CHECK(both(q,data)->used==b(0));
}
void whole() {
    auto q=request();
    const auto expect=[&](Count limit,int first,Count bytes) {
        q.ceiling=b(limit);
        auto p=both(q);
        CHECK(p && p->tail==Cuts{first,q.count.active} && p->used==b(bytes));
        CHECK(p->device(3)==(q.mode.mtp && first<=3 ? 0 : -1));
    };
    expect(0,4,0); expect(1,4,0); expect(2,3,2); expect(12,3,2); expect(13,2,13);
    expect(22,1,22); expect(29,1,22); expect(30,0,30);
    q.count.slots=0; expect(130,4,0);
    q.count.slots=2; expect(130,3,2);
    q.count.slots=3; expect(130,2,13);
    q.count={4,4,5}; q.mode.mtp=true; expect(102,3,102); expect(130,0,130);
    q=request(200);
    CHECK(both(q,Weights{sample}.first(8))->tail==Cuts{4,3});
    CHECK(both(q,Weights{sample}.last(5))->tail==Cuts{2,3});
}
void experts() {
    for (auto [limit,first,pack,used] : std::to_array<std::array<unsigned,4>>({
            {1,4,3,0},{2,3,3,2},{6,2,3,6},{9,1,3,9},{14,0,3,14},{20,0,3,14},
            {21,0,2,21},{27,0,1,27},{30,0,0,30}})) {
        auto p=both(request(limit,true));
        CHECK(p && p->tail==Cuts{static_cast<int>(first),static_cast<int>(pack)} && p->used==b(used));
        for (unsigned i=0; i<3; ++i) {
            const auto& row=p->rows.at(i);
            CHECK(row.host_experts==(i>=first && i<pack) && row.device==(i>=first ? 0 : -1));
            const Count amount=i<first ? 0 : row.total.count()-(i<pack ? row.experts.count() : Count{0});
            CHECK(row.assigned==b(amount));
        }
        CHECK(p->keep_host("blk.2.ffn_gate_up_exps.weight")==(first<=2 && pack>2));
        CHECK(p->keep_host("blk.2.ffn_down_exps.weight")==p->keep_host("blk.2.ffn_gate_up_exps.weight"));
        CHECK(!p->keep_host("blk.2.dense") && !p->keep_host("blk.3.ffn_up_exps.weight"));
    }
}
void conflicts() {
    auto q=request(200,true);
    Callback obs;
    for (int change=0; change<8; ++change) {
        auto invalid=q;
        switch (change) {
        case 0: invalid.mode.qwen4exp=false; break;
        case 1: invalid.points={}; break;
        case 2: invalid.points=dual; break;
        case 3: invalid.ceiling.reset(); break;
        case 4: invalid.hook=obs.bind(); break;
        case 5: invalid.mode.tensor=true; break;
        case 6: invalid.mode.overrides=true; break;
        case 7: invalid.mode.mtp=true; invalid.count.active=4; break;
        }
        CHECK(both(invalid).error()==E::expert_options);
    }
    CHECK(obs.observed.empty());
    CHECK(both(q,Weights{sample}.first(4)).value().used==b(0)); // отсутствует голова
    auto broken=sample;
    broken[5].bytes={}; broken[6].bytes={};
    CHECK(both(q,broken).error()==E::expert_geometry);
    broken=sample; broken[4].bytes={};
    CHECK(both(q,broken).error()==E::expert_geometry);
    q.count.active=0;
    CHECK(both(q).error()==E::expert_geometry);
    q=request(); q.mode.tensor=true;
    CHECK(both(q).error()==E::tensor_split);
}
void custom() {
    Callback capture;
    auto q=request(10);
    q.count.slots=0; q.hook=capture.bind(); q.points=dual;
    const auto first=plan_layers<B>(q,sample);
    CHECK(first && !first->tail && first->device(0)==0 && first->device(4)==0 && first->used==b(10));
    CHECK(capture.observed==std::vector<std::pair<int,Count>>{{0,8},{1,9},{2,11},{3,100},{4,2}});
    capture={1};
    CHECK(plan_layers<B>(q,sample)->used==b(0) && capture.observed.size()==5);
    capture={0,1};
    CHECK(plan_layers<B>(q,sample).error()==E::callback && capture.observed.size()==2);
    capture={};
    CHECK(plan_layers<B>(q,sample)==first);
    capture={}; q.ceiling.reset();
    CHECK(plan_layers<B>(q,sample)->used==b(130));
}
void overflow() {
    auto q=request(top);
    q.count={1,1,2};
    std::array weights{NamedWeight{"blk.0.x",b(top-1)},NamedWeight{"output.weight",b(1)}};
    CHECK(both(q,weights)->used==b(top));
    weights[0].bytes=b(top);
    CHECK(both(q,weights)->used==b(1));
    q.mode.qwen4exp=false;
    CHECK(both(q,weights)->used==b(top) && both(q,weights)->device(1)==-1);
    Callback obs;
    q.hook=obs.bind(); q.ceiling.reset();
    CHECK(plan_layers<A>(q,weights).error()==E::overflow);
    obs.observed.clear();
    weights[1].name="blk.0.y";
    CHECK(both(q,weights).error()==E::overflow && obs.observed.empty());
    weights[0].name="token_embd.weight"; weights[1].name="output_hc_gamma";
    CHECK(both(q,weights).error()==E::overflow && obs.observed.empty());
    q=request(5);
    CHECK(plan_layers<Fixed<0,3>>(q,sample).error()==E::invalid_policy);
    CHECK(plan_layers<Fixed<1,0>>(q,sample).error()==E::invalid_policy);
    CHECK(plan_layers<Fixed<-1,3>>(q,sample).error()==E::invalid_policy);
    CHECK(plan_layers<Fixed<4,4>>(q,sample).error()==E::invalid_policy);
}
void oracle() {
    std::mt19937_64 rng{409};
    for (int n=1; n<=6; ++n) {
        std::vector<std::string> names;
        names.reserve(static_cast<std::size_t>(n)*2);
        for (int j=0; j<n; ++j) {
            names.push_back("blk."+std::to_string(j)+".dense");
            names.push_back("blk."+std::to_string(j)+".ffn_up_exps.weight");
        }
        for (int pass=0; pass<10; ++pass) {
            std::vector<NamedWeight> weights;
            for (const auto& name : names) weights.push_back({name,b(1+rng()%8)});
            const auto head=1+rng()%9;
            weights.push_back({"output.weight",b(head)});
            for (bool split : {false,true}) for (int minimum=0; minimum<=n; ++minimum) {
                for (Count limit=1; limit<=80; ++limit) {
                    const LayerRequest q{{n,n,n+1-minimum},{true,split},single,b(limit)};
                    auto result=both(q,weights);
                    // Независимый полный перебор: в лексикографическом порядке длин обоих суффиксов.
                    Cuts best{n+1,n};
                    Count used=0;
                    for (int d=minimum; d<=n && !used; ++d) {
                        for (int p=d; p<=n && !used; ++p) {
                            Count cost=head;
                            for (int i=d; i<n; ++i) {
                                auto offset=static_cast<std::size_t>(2*i);
                                cost+=weights[offset].bytes.count();
                                if (!split || i>=p) cost+=weights[offset+1].bytes.count();
                            }
                            if (cost<=limit) { best={d,split ? p : n}; used=cost; }
                        }
                    }
                    CHECK(result && result->tail==best && result->used==b(used));
                    CHECK(result->device(static_cast<std::size_t>(n))==(used ? 0 : -1));
                    for (int i=0; i<n; ++i) {
                        const auto& slot=result->rows[static_cast<std::size_t>(i)];
                        CHECK(slot.device==(i>=best.dense ? 0 : -1));
                        CHECK(slot.host_experts==(split && i>=best.dense && i<best.pack));
                    }
                }
            }
        }
    }
}
void parallel() {
    const auto q=request(21,true);
    const auto fixed=both(q);
    CHECK(fixed);
    constexpr std::size_t n=8;
    std::barrier<> gate{static_cast<std::ptrdiff_t>(n)};
    std::array<unsigned,n> hits{};
    {
        std::array<std::jthread,n> workers;
        for (std::size_t i=0; i<n; ++i) workers[i]=std::jthread([&,i]{
            gate.arrive_and_wait();
            for (int j=0; j<256; ++j) {
                const auto p=i%2 ? plan_layers<A>(q,sample) : plan_layers<B>(q,sample);
                if (p==fixed) ++hits[i];
            }
        });
    }
    for (auto n_passed : hits) CHECK(n_passed==256);
}
void run(int id) {
    constexpr std::array<void(*)(),14> tasks{contract,names,validation,accounting,no_graphics,boundaries,
        generic,whole,experts,conflicts,custom,overflow,oracle,parallel};
    tasks.at(static_cast<std::size_t>(id-1))();
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,14,run); }

#include "nexus_next/device_rank.hpp"
#include "nexus_next/device_scan.hpp"
#include "assertions.hpp"
#include <algorithm>
#include <array>
#include <barrier>
#include <set>
#include <thread>

namespace {
using namespace nexus::next::v1;
using R = RoutePlan;
using E = FamilyError;
using D = DeviceError;
using Why = DeviceReason;
constexpr DeviceView cpu{"CPU","CPU",false};
constexpr DeviceView cuda{"CUDA0","CUDA",true};
constexpr DeviceView vk{"Vulkan0","Vulkan",true};
constexpr std::array<DeviceView,5> all{cpu,cuda,{"CUDA1","CUDA",true},vk,{"Vulkan1","Vulkan",true}};
constexpr DeviceIntent any_gpu{true};
struct BadVersion {
    static constexpr int version = 2;
    static DeviceResult select(DeviceIntent, DeviceList) noexcept;
};
struct BadArguments {
    static constexpr int version = 1;
    static DeviceResult select(DeviceIntent&, DeviceList);
};
static_assert(!DevicePolicyV1<BadVersion> && !DevicePolicyV1<BadArguments>);
struct MissingDefault {
    MissingDefault() = delete;
    static constexpr int version = 1;
    static MissingDefault standard();
    FamilyResult<void> add(FamilyRule rule);
    std::span<const FamilyRule> rules() const & noexcept;
    FamilyResult<FamilyRule> choose(FamilyInput, std::string_view) const;
};
static_assert(!RegistryV1<DeviceScan> && !RegistryV1<MissingDefault>);
static_assert(RegistryV1<Families> && RegistryV1<IndexedFamilies>);
static_assert(DevicePolicyV1<DeviceRank> && DevicePolicyV1<DeviceScan>);

constexpr FamilyInput model(std::string_view name, Features flags={}) { return {name,"model",flags}; }
void denied(const FamilyResult<void>& admission, E error) {
    CHECK(!admission && admission.error() == FamilyFailure{error});
}
void denied(const FamilyResult<FamilyRule>& match, E error, std::string expected={}) {
    CHECK(!match && match.error() == FamilyFailure{error,expected});
}

template<RegistryV1 Rules> void catalog() {
    const auto registry = Rules::standard();
    std::set<std::string> names;
    constexpr std::array<std::string_view,6> expected{"qwen","qwen4","llama","gpt","gemma","phi"};
    constexpr std::array<R,6> plans{R::transformer,R::qwen4,R::transformer,R::local_gpt,
                                   R::transformer,R::transformer};
    CHECK(registry.rules().size() == expected.size());
    std::size_t n{};
    for (const auto& family : registry.rules()) {
        CHECK(family.name == expected[n] && family.plan == plans[n]);
        for (const auto& name : family.architectures) {
            CHECK(names.insert(name).second);
            CHECK(registry.choose(model(name),"auto") == family);
            CHECK(registry.choose(model(name),family.name) == family);
        }
        ++n;
    }
    CHECK(names.size() == 29);
    CHECK(names.contains("qwen4exp") && names.contains("mistral-large4") && names.contains("phimoe"));
}

template<RegistryV1 Rules> void reject_duplicates() {
    auto registry = Rules::standard();
    for (const auto* key : {"", "auto", "manual", "state", "moe", "generic", "phi"})
        denied(registry.add({key,{"lab"}}), E::invalid_dispatch_rule);
    denied(registry.add({"lab",{}}), E::invalid_dispatch_rule);
    denied(registry.add({"lab",{""}}), E::duplicate_dispatch_architecture);
    denied(registry.add({"lab",{"bloom","bloom"}}), E::duplicate_dispatch_architecture);
    denied(registry.add({"lab",{"bloom","llama"}}), E::duplicate_dispatch_architecture);
    CHECK(registry.rules().size() == 6);
    CHECK(registry.choose(model("bloom"),"generic") == FamilyRule{"generic",{},R::plain});
    CHECK(registry.add({"lab",{"bloom"}}));
    CHECK(registry.rules().size() == 7);
}

template<RegistryV1 Rules> void extension() {
    Rules empty;
    CHECK(empty.rules().empty());
    CHECK(empty.choose(model("llama"),"auto") == FamilyRule{"generic",{},R::plain});
    CHECK(empty.add({"private",{"llama"},R::plain}));
    CHECK(empty.choose(model("llama"),"auto") == FamilyRule{"private",{"llama"},R::plain});
    auto registry = Rules::standard();
    const auto original = registry;
    const auto before = registry.choose(model("llama"),"auto");
    CHECK(before);
    CHECK(registry.add({"lab",{"bloom"},R::transformer}));
    CHECK(registry.choose(model("bloom"),"auto") == FamilyRule{"lab",{"bloom"},R::transformer});
    CHECK(original.choose(model("bloom"),"auto") == FamilyRule{"generic",{},R::plain});
    for (int i=0;i<32;++i) {
        const auto label = std::to_string(i);
        CHECK(registry.add({"plugin"+label,{"arch"+label}}));
        CHECK(registry.choose(model("arch"+label),"auto") == FamilyRule{"plugin"+label,{"arch"+label}});
    }
    denied(registry.add({"mixed",{"arch32","arch12"}}), E::duplicate_dispatch_architecture);
    for (const auto* near : {"arch","arch01","arch32","arch9a","qwen4ex","qwen4expa","zzlast"})
        CHECK(registry.choose(model(near),"auto") == FamilyRule{"generic",{},R::plain});
    CHECK(registry.choose(model("arch12"),"auto") == FamilyRule{"plugin12",{"arch12"}});
    CHECK(original.choose(model("arch12"),"auto") == FamilyRule{"generic",{},R::plain});
    empty = registry;
    CHECK(empty.choose(model("arch12"),"auto") == FamilyRule{"plugin12",{"arch12"}});
    CHECK(empty.add({"private",{"another"}}));
    CHECK(registry.choose(model("another"),"auto") == FamilyRule{"generic",{},R::plain});
    Rules moved;
    moved = std::move(empty);
    CHECK(moved.choose(model("another"),"auto") == FamilyRule{"private",{"another"}});
    CHECK(moved.choose(model("llama"),"auto") == before);
    CHECK(before == registry.choose(model("llama"),"auto"));
    CHECK(before->architectures.size() == 5 && before->architectures.front() == "llama");
}

template<RegistryV1 Rules> void fallback() {
    const auto registry = Rules::standard();
    Features flags{};
    const FamilyRule general{"generic",{},R::plain};
    CHECK(registry.choose(model("bloom"),"auto") == general);
    flags.experts = true;
    CHECK(registry.choose(model("deepseek2",flags),"auto") == FamilyRule{"moe",{},R::routed});
    flags.stateful = true;
    CHECK(registry.choose(model("mamba",flags),"auto") == FamilyRule{"state",{},R::recurrent});
    const auto bound = registry.choose(model("qwen4exp",flags),"auto");
    CHECK(bound && bound->name == "qwen4" && bound->plan == R::qwen4);
    CHECK(registry.choose(model("qwen4exp",flags),"generic") == general);
    denied(registry.choose(model("qwen4exp",flags),"qwen"),E::variant_mismatch,"qwen4");
    flags.experts = false;
    CHECK(registry.choose(model("mamba",flags),"state") == FamilyRule{"state",{},R::recurrent});
    denied(registry.choose(model("mamba",flags),"moe"),E::variant_mismatch,"state");
    denied(registry.choose(model("llama"),"manual"),E::variant_mismatch,"llama");
}

template<RegistryV1 Rules> void exclusions() {
    const auto registry = Rules::standard();
    for (const auto* name : {"clip","t5","t5encoder","modernbert","embedder","paddleocr","gemma4-assistant"}) {
        denied(registry.choose(model(name),"generic"),E::unsupported_noncausal_or_auxiliary_model);
        denied(registry.choose(model(name,{false}),"auto"),E::unsupported_noncausal_or_auxiliary_model);
    }
    denied(registry.choose({"llama","adapter",{}},"generic"),E::unsupported_noncausal_or_auxiliary_model);
    denied(registry.choose(model("llama",{true,false}),"auto"),E::unsupported_noncausal_or_auxiliary_model);
    denied(registry.choose(model("llama",{true,true,true}),"generic"),E::unsupported_noncausal_or_auxiliary_model);
    denied(registry.choose(model("unknown",{false}),"generic"),E::unsupported_gguf_architecture);
    denied(registry.choose(model(""),"auto"),E::unsupported_gguf_architecture);
}

void route(DeviceIntent intent, DeviceList devices, DeviceRoute expected) {
    CHECK(select_device<DeviceRank>(intent,devices) == expected);
    CHECK(select_device<DeviceScan>(intent,devices) == expected);
}
void missing(DeviceIntent intent, DeviceList devices, D error) {
    CHECK(select_device<DeviceRank>(intent,devices) == std::unexpected(error));
    CHECK(select_device<DeviceScan>(intent,devices) == std::unexpected(error));
}
void permutations() {
    std::array<std::size_t,5> order{0,1,2,3,4};
    std::size_t samples = 0;
    do {
        std::array<DeviceView,5> snapshot{};
        std::array<std::size_t,5> positions{};
        for (std::size_t i=0;i<snapshot.size();++i) {
            snapshot[i] = all[order[i]];
            positions[order[i]] = i;
        }
        route({},snapshot,{positions[0],Why::no_gpu_budget_using_cpu});
        route(any_gpu,snapshot,{std::min(positions[3],positions[4]),Why::gpu});
        for (std::size_t n=1;n<all.size();++n)
            route({true,all[n].name},snapshot,{positions[n],Why::gpu});
        missing({true,"GPU7"},snapshot,D::requested_gpu_unavailable);
        ++samples;
    } while (std::next_permutation(order.begin(),order.end()));
    CHECK(samples == 120);
}
template<RegistryV1 Rules> void parallel() {
    const auto registry = Rules::standard();
    constexpr std::size_t count = 8;
    std::barrier<> gate{static_cast<std::ptrdiff_t>(count)};
    std::array<unsigned,count> passed{};
    {
        std::array<std::jthread,count> threads;
        for (std::size_t i=0;i<count;++i) {
            threads[i] = std::jthread([&,i]{
                gate.arrive_and_wait();
                for (int j=0;j<1000;++j) {
                    const auto found = registry.choose(model("qwen4exp"),"auto");
                    const auto dev = i%2 ? select_device<DeviceRank>(any_gpu,all)
                                         : select_device<DeviceScan>(any_gpu,all);
                    if (found && found->plan == R::qwen4 && dev == DeviceRoute{3,Why::gpu}) ++passed[i];
                }
            });
        }
    }
    for (const auto hits : passed) CHECK(hits == 1000);
    CHECK(registry.rules().size() == 6);
}
void run(int id) {
    switch (id) {
    case 1: catalog<Families>(); catalog<IndexedFamilies>(); break;
    case 2: reject_duplicates<Families>(); reject_duplicates<IndexedFamilies>(); break;
    case 3: extension<Families>(); extension<IndexedFamilies>(); break;
    case 4: fallback<Families>(); fallback<IndexedFamilies>(); break;
    case 5: exclusions<Families>(); exclusions<IndexedFamilies>(); break;
    case 6:
        route({},all,{0,Why::no_gpu_budget_using_cpu});
        route({},std::array{cuda,vk,cpu,cpu},{2,Why::no_gpu_budget_using_cpu});
        missing({},{},D::missing_cpu_backend);
        missing({},std::array{cuda},D::missing_cpu_backend);
        missing(any_gpu,{},D::missing_cpu_backend);
        break;
    case 7:
        route(any_gpu,all,{3,Why::gpu});
        route({true,"CUDA1"},all,{2,Why::gpu});
        route({true,"Vulkan1"},all,{4,Why::gpu});
        route(any_gpu,std::array{cpu,cuda,cuda},{1,Why::gpu});
        route({true,"CUDA0"},std::array{vk,cuda,cuda},{1,Why::gpu});
        missing({true,"CUDA"},all,D::requested_gpu_unavailable);
        missing({true,"cuda0"},all,D::requested_gpu_unavailable);
        break;
    case 8: {
        constexpr std::array only_cpu{cpu};
        for (auto intent : {DeviceIntent{true,"CUDA0"},DeviceIntent{true,{},true},
                            DeviceIntent{true,{},false,true},DeviceIntent{true,{},false,false,true}})
            missing(intent,only_cpu,D::requested_gpu_unavailable);
        route(any_gpu,only_cpu,{0,Why::no_discrete_gpu_using_cpu});
        missing({false,"CUDA0"},all,D::device_requires_gpu_budget);
        route(any_gpu,std::array{DeviceView{"","Vulkan",true},cpu},{1,Why::no_discrete_gpu_using_cpu});
        missing({},std::array{DeviceView{"","CPU",false}},D::missing_cpu_backend);
        break;
    }
    case 9: permutations(); break;
    case 10: parallel<Families>(); parallel<IndexedFamilies>(); break;
    default: CHECK(false);
    }
}
} // namespace
int main(int argc, char** argv) { return test::run(argc,argv,10,run); }

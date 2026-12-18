#include "nexus_next/placement_receipt.hpp"
#include "nexus_next/checked_bounds.hpp"
#include "nexus_next/checked_bits.hpp"
#include "assertions.hpp"
#include <array>
#include <barrier>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>

namespace {
using namespace nexus::next::v1;
namespace fs=std::filesystem;
using E=LoadError;
constexpr Count top=std::numeric_limits<Count>::max();
constexpr Bytes b(Count n) { return Bytes{n}; }
constexpr MiB mb(Count n) { return MiB{n}; }
std::string utf8(const fs::path& path) {
    auto u=path.u8string();
    return {reinterpret_cast<const char*>(u.data()),u.size()};
}
struct File final {
    fs::path dir, path;
    std::string name;
    explicit File(std::string_view content="GGUF") {
        std::random_device rng;
        for (int i=0; i<10; ++i) {
            dir=fs::temp_directory_path()/("nexus-u-"+std::to_string(rng()));
            if (fs::create_directory(dir)) {
                path=dir/u8"тест байтов.bin";
                name=utf8(path);
                append(content);
                return;
            }
        }
        throw std::runtime_error("temp_directory_unavailable");
    }
    void append(std::string_view bytes) const {
        std::ofstream out(path,std::ios::app|std::ios::binary);
        out << bytes;
        out.close();
        if (!out) throw std::runtime_error("fixture_io_failed");
    }
    ModelSource open() const { return ModelSource::open(name).value(); }
    File(const File&)=delete;
    File& operator=(const File&)=delete;
    ~File() {
        std::error_code ec;
        fs::remove(path,ec);
        fs::remove(dir,ec);
    }
};
enum class Fault { none, fail, empty, acquire_throw, verify_fail, verify_throw };
struct Metrics { int acquired{},verified{},released{},accessible{}; };
template<int Tag>
struct Loader {
    static constexpr int version=1;
    struct Resource { std::FILE* file; Metrics* stats; };
    Metrics& stats;
    Fault fault=Fault::none;
    std::FILE* observed=nullptr;
    bool correct=false;
    LoadResult<Resource*> acquire(std::FILE* file,const LoadPlan& plan) {
        ++stats.acquired;
        observed=file;
        correct=plan.entry==Entry::manual_path ? !file : file && std::ftell(file)==0 && std::fgetc(file)=='G';
        if (fault==Fault::fail) return std::unexpected(E::cancelled);
        if (fault==Fault::empty) return nullptr;
        if (fault==Fault::acquire_throw) throw std::runtime_error("acquire");
        return new Resource{file,&stats};
    }
    LoadResult<void> verify(Resource*) {
        ++stats.verified;
        if (fault==Fault::verify_throw) throw std::runtime_error("verify");
        if (fault==Fault::verify_fail) return std::unexpected(E::resource_check);
        return {};
    }
    static void release(Resource* value) noexcept {
        ++value->stats->released;
        if (value->file && std::fseek(value->file,0,SEEK_SET)==0 && std::fgetc(value->file)=='G')
            ++value->stats->accessible;
        delete value;
    }
};
using A=Loader<0>;
using B=Loader<1>;
using Lease=ModelLease<A>;
struct BadVersion : A { static constexpr int version=2; };
struct BadRelease : A { static void release(Resource*); };
static_assert(LoaderV1<A> && LoaderV1<B> && !LoaderV1<BadVersion> && !LoaderV1<BadRelease>);
static_assert(!std::is_copy_constructible_v<ModelSource> && !std::is_copy_assignable_v<ModelSource>);
static_assert(!std::is_copy_constructible_v<Lease> && !std::is_copy_assignable_v<Lease>);
static_assert(std::is_nothrow_move_constructible_v<ModelSource> && std::is_nothrow_move_assignable_v<ModelSource>);
static_assert(std::is_nothrow_move_constructible_v<Lease> && std::is_nothrow_move_assignable_v<Lease>);
void contract() {
    CHECK(load_reason(E::cancelled)=="cancelled" && load_reason(E::provider_failed)=="model_load_failed");
    for (unsigned i=0; i<=static_cast<unsigned>(E::unexpected_gpu); ++i) {
        const auto label=load_reason(static_cast<E>(i));
        CHECK(!label.empty() && label!="unknown_model_load_error");
        for (unsigned j=0; j<i; ++j) CHECK(load_reason(static_cast<E>(j))!=label);
    }
    CHECK(!std::is_same_v<A::Resource,B::Resource>);
}
void reading() {
    File file;
    auto source=file.open();
    CHECK(source.size()==b(4) && source.check());
    auto* fp=source.borrow();
    for (char c : std::string_view{"GGUF"}) CHECK(std::fgetc(fp)==c);
    CHECK(std::fgetc(fp)==EOF && std::feof(fp));
    CHECK(source.restart() && !std::feof(fp) && std::fgetc(fp)=='G');
    File zero{""};
    auto empty=zero.open();
    CHECK(empty.size()==b(0) && empty.check() && empty.restart());
    CHECK(std::fgetc(empty.borrow())==EOF);
}
void missing() {
    File file;
    CHECK(ModelSource::open(file.name+".missing").error()==E::unavailable);
    CHECK(ModelSource::open(utf8(file.dir)).error()==E::not_regular);
    CHECK(ModelSource::open(file.name+'\0'+"tail").error()==E::invalid_path);
    CHECK(ModelSource::open("").error()==E::invalid_path);
    Metrics stats;
    A provider{stats};
    CHECK(Lease::begin({}, {}, provider).error()==E::source_mismatch);
    CHECK(Lease::begin(file.open(), {Entry::manual_path}, provider).error()==E::source_mismatch);
    CHECK(stats.acquired==0);
}
void changes() {
    File file;
    auto first=file.open();
    auto moved=std::move(first);
    CHECK(!first.borrow() && first.check().error()==E::source_closed && first.size()==b(0));
    CHECK(first.restart().error()==E::source_closed);
    CHECK(moved.size()==b(4) && moved.check());
    file.append("X");
    CHECK(moved.check().error()==E::source_changed && moved.restart().error()==E::source_changed);
    Metrics stats;
    A provider{stats};
    CHECK(Lease::begin(std::move(moved),{},provider).error()==E::source_changed);
    CHECK(!stats.acquired && !stats.released && file.open().size()==b(5));
}
void mapping() {
    ModelRequest request;
    for (auto mode : {MapPolicy::automatic,MapPolicy::legacy,MapPolicy::demand}) {
        request.mapping=mode;
        auto plan=prepare_model(request);
        CHECK(plan && plan->layers==0 && plan->weights==mb(0) && plan->control.repack && !plan->control.split);
        CHECK(plan->mapping==(mode==MapPolicy::demand ? Mapping::demand : Mapping::mmap));
    }
    request.access.windows=true;
    CHECK(prepare_model(request).error()==E::invalid_mapping);
    request.access.strict=true;
    CHECK(prepare_model(request).error()==E::invalid_mapping);
    request.repack=false;
    CHECK(prepare_model(request)->mapping==Mapping::views);
    request.entry=Entry::manual_path;
    CHECK(prepare_model(request).error()==E::invalid_mapping);
    request.entry=Entry::inspected;
    request.mapping=MapPolicy::legacy;
    CHECK(prepare_model(request).error()==E::invalid_mapping);
    request.access.windows=false;
    request.mapping=static_cast<MapPolicy>(255);
    CHECK(prepare_model(request).error()==E::invalid_mapping);
    request.mapping=MapPolicy::legacy; request.entry=static_cast<Entry>(255);
    CHECK(prepare_model(request).error()==E::invalid_mapping);
    request={}; request.target.actual=mb(1);
    CHECK(prepare_model(request).error()==E::invalid_budget);
    request.target={}; request.target.split=true;
    CHECK(prepare_model(request).error()==E::invalid_budget);
}
void gpu() {
    ModelRequest request;
    for (int layers : {-1,0,1,4096}) {
        request.target={true,true,layers,mb(1048576),mb(1048575)};
        const auto plan=prepare_model(request);
        CHECK(plan && plan->layers==layers && plan->weights==mb(1) && plan->control.split);
    }
    for (int layers : {std::numeric_limits<int>::min(),-2,4097,std::numeric_limits<int>::max()}) {
        request.target.layers=layers;
        CHECK(prepare_model(request).error()==E::invalid_layers);
    }
    request.target={true,false,-1,mb(1),mb(0)};
    CHECK(prepare_model(request)->weights==mb(1));
    for (auto n : {Count{0},Count{1048577},top}) {
        request.target.actual=mb(n);
        CHECK(prepare_model(request).error()==E::invalid_budget);
    }
    request.target={true,true,-1,mb(7),mb(7)};
    CHECK(prepare_model(request).error()==E::invalid_budget);
    request.target.experts=mb(top);
    CHECK(prepare_model(request).error()==E::invalid_budget);
    request.target.experts=mb(1); request.target.split=false;
    CHECK(prepare_model(request).error()==E::invalid_budget);
    request.target.split=true; request.access.strict=true; request.repack=false;
    CHECK(prepare_model(request).error()==E::invalid_budget);
}
template<LoaderV1 Provider>
void check_swap(const File& file) {
    Metrics stats;
    Provider provider{stats};
    {
        auto source=file.open();
        auto* same=source.borrow();
        CHECK(std::fgetc(same)=='G');
        auto loaded=ModelLease<Provider>::begin(std::move(source),{},provider);
        CHECK(loaded && *loaded && provider.correct && provider.observed==same);
        CHECK(!source.borrow() && loaded->get()->file==same && stats.acquired==1 && stats.verified==1);
    }
    CHECK(stats.released==1 && stats.accessible==1);
    {
        auto loaded=ModelLease<Provider>::begin({}, {Entry::manual_path},provider);
        CHECK(loaded && provider.correct && !provider.observed && stats.acquired==2);
    }
    CHECK(stats.released==2 && stats.verified==2 && stats.accessible==1);
}
void swap_providers() {
    File file; check_swap<A>(file); check_swap<B>(file);
}
void faults() {
    File file;
    for (auto fault : {Fault::fail,Fault::empty,Fault::acquire_throw,Fault::verify_fail,Fault::verify_throw}) {
        Metrics stats;
        A provider{stats,fault};
        auto failure=E::source_closed;
        std::string reason;
        try {
            auto result=Lease::begin(file.open(),{},provider);
            CHECK(!result);
            failure=result.error();
        } catch (const std::runtime_error& error) { reason=error.what(); }
        CHECK(stats.acquired==1 && provider.correct);
        const bool post=fault==Fault::verify_fail || fault==Fault::verify_throw;
        CHECK(stats.verified==int(post) && stats.released==int(post) && stats.accessible==int(post));
        if (fault==Fault::acquire_throw) CHECK(reason=="acquire");
        else if (fault==Fault::verify_throw) CHECK(reason=="verify");
        else if (fault==Fault::verify_fail) CHECK(failure==E::resource_check);
        else if (fault==Fault::empty) CHECK(failure==E::provider_failed);
        else CHECK(failure==E::cancelled);
    }
}
void movement() {
    File file;
    Metrics stats;
    A provider{stats};
    {
        auto first=Lease::begin(file.open(),{},provider).value();
        auto second=Lease::begin(file.open(),{},provider).value();
        auto* saved=second.get();
        first=std::move(second);
        CHECK(!second && first.get()==saved && stats.released==1 && stats.accessible==1);
        auto third=std::move(first);
        CHECK(!first && third.get()==saved);
        third.reset(); third.reset();
        CHECK(!third && stats.released==2 && stats.accessible==2);
        third=Lease::begin(file.open(),{},provider).value();
    }
    CHECK(stats.acquired==3 && stats.released==3 && stats.accessible==3);
}

constexpr BackingView cpu{1,"CPU",false,true}, accelerator{2,"Device",true,false};
LoadResult<PlacementReceipt> receipt(bool graphics,std::span<const BufferView> buffers,
                                    std::span<const WeightView> weights={}) {
    auto left=account_model<CheckedBounds>(graphics,buffers,weights);
    auto right=account_model<CheckedBits>(graphics,buffers,weights);
    CHECK(left==right);
    return left;
}
void groups() {
    const auto weights=std::to_array<WeightView>({
        {0,false,"skip",cpu,b(100)}, {1,true,"skip",cpu,b(100)},
        {2,false,"blk.0.attn",cpu,b(7)}, {2,false,"blk.0.attn",cpu,b(7)},
        {3,false,"blk.0.ffn",cpu,b(8)}, {4,false,"blk.0.ffn_exps.weight",cpu,b(9)},
        {5,false,"blk.12",cpu,b(10)}, {6,false,"output_norm.weight",cpu,b(12)},
        {7,false,"model.token_embd.weight",cpu,b(13)}, {8,false,"extra",{},b(14)}});
    const auto report=receipt(false,{},weights);
    CHECK(report && report->total_logical==b(73) && report->gpu_logical==b(0));
    const std::vector<PlacedWeight> expected={
        {"blk.0","CPU",false,b(15)},{"blk.0.experts","CPU",false,b(9)},
        {"blk.12","CPU",false,b(10)},{"head","CPU",false,b(12)},
        {"input","CPU",false,b(13)},{"other","unbacked",false,b(14)}};
    CHECK(report->weights==expected);
}
void splitting() {
    constexpr BackingView twin{3,"Device",true,false}, host{4,"HostBuffer",true,true};
    const auto buffers=std::to_array<BufferView>({
        {accelerator,b(20),b(7),b(3)}, {twin,b(20),b(7),b(3)}, {host,b(77),b(75),b(8)}});
    auto weights=std::to_array<WeightView>({
        {1,false,"output",accelerator,b(5)}, {2,false,"output",twin,b(4)}, {3,false,"output",host,b(7)}});
    const auto report=receipt(true,buffers,weights);
    CHECK(report && report->gpu_model==b(40) && report->gpu_all==b(60));
    CHECK(report->total_logical==b(16) && report->gpu_logical==b(9));
    CHECK(report->weights.size()==3 && !report->weights.back().gpu);
    weights[1].backing={accelerator.key,"Conflict",true,false};
    CHECK(receipt(true,buffers,weights).error()==E::resource_check);
}
void overflow() {
    for (auto type : {cpu,accelerator}) {
        std::array buffers{BufferView{type,b(top),{},{}},BufferView{type,{},{},{}}};
        CHECK(receipt(type.gpu(),buffers));
        buffers[0].compute=b(1);
        CHECK(receipt(type.gpu(),buffers).error()==E::accounting_overflow);
        buffers[0].compute={}; buffers[1].model=b(1);
        CHECK(receipt(type.gpu(),buffers).error()==E::accounting_overflow);
        buffers[1].model={};
        std::array weights{WeightView{1,false,"x",type,b(top)},WeightView{2,false,"x",type,b(0)}};
        CHECK(receipt(type.gpu(),buffers,weights)->total_logical==b(top));
        weights[1].size=b(1);
        CHECK(receipt(type.gpu(),buffers,weights).error()==E::accounting_overflow);
        weights[1].name="output";
        CHECK(receipt(type.gpu(),buffers,weights).error()==E::accounting_overflow);
    }
}
void verification() {
    CHECK(receipt(true,{}).error()==E::gpu_placement_missing);
    std::array buffers{BufferView{accelerator,{},b(1),{}}};
    CHECK(receipt(true,buffers).error()==E::gpu_placement_missing);
    CHECK(receipt(false,buffers).error()==E::unexpected_gpu);
    std::array weights{WeightView{1,false,"x",accelerator,b(1)}};
    CHECK(receipt(false,{},weights).error()==E::unexpected_gpu);
    CHECK(receipt(false,{})->weights.empty());
}
void parallel() {
    File file;
    constexpr std::size_t n=8;
    std::barrier<> gate{static_cast<std::ptrdiff_t>(n)};
    std::array<unsigned,n> hits{};
    {
        std::array<std::jthread,n> workers;
        for (std::size_t i=0; i<n; ++i) workers[i]=std::jthread([&,i]{
            for (int step=0; step<32; ++step) {
                Metrics stats;
                A provider{stats};
                auto src=file.open();
                const bool first=std::fgetc(src.borrow())=='G';
                gate.arrive_and_wait();
                auto lease=Lease::begin(std::move(src),{},provider);
                const bool second=lease && provider.correct && std::ftell(lease->get()->file)==1;
                lease=std::unexpected(E::cancelled);
                if (first && second && stats.acquired==1 && stats.released==1 && stats.accessible==1) ++hits[i];
            }
        });
    }
    for (auto count : hits) CHECK(count==32);
}
void run(int id) {
    constexpr std::array<void(*)(),14> tasks{contract,reading,missing,changes,mapping,gpu,swap_providers,
        faults,movement,groups,splitting,overflow,verification,parallel};
    tasks.at(static_cast<std::size_t>(id-1))();
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,14,run); }

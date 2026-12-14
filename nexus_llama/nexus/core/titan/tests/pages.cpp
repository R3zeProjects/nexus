#include "nexus_next/pages.hpp"
#include "nexus_next/checked_bounds.hpp"
#include "nexus_next/checked_bits.hpp"
#include "assertions.hpp"
#include <algorithm>
#include <array>
#include <barrier>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
using namespace nexus::next::v1;
using A=CheckedBounds;
using B=CheckedBits;
using E=PageFault;
using K=PageKind;
constexpr auto top=std::numeric_limits<Count>::max();
constexpr auto bound=page_detail::address_limit;
constexpr Bytes b(Count n) { return Bytes{n}; }
constexpr PageRequest request(Count size=64,Count threshold=64,bool demand=false,std::size_t alignment=64) noexcept {
    return {b(size),alignment,{true,demand,b(threshold)}};
}
bool is(PageBlock block,unsigned char fill) {
    auto* p=static_cast<unsigned char*>(block.data);
    return p && std::all_of(p,p+block.size,[=](auto value) { return value==fill; });
}
enum class Mode { ok, missing, odd };
struct Pool {
    alignas(128) std::array<unsigned char,8448> data{};
    Mode mapping=Mode::ok,ordinary=Mode::ok;
    bool huge=false,discard=false;
    int maps{},heaps{},closed{},discarded{},small{};
    int newest=0;
    void* take(Mode mode,std::size_t n,bool mapped) noexcept {
        if (mode==Mode::missing || n>4096 || newest==2) return nullptr;
        auto* raw=data.data()+128+newest*4224+(mode==Mode::odd?1:0);
        ++newest;
        if (mapped) std::memset(raw,0,n);
        return raw;
    }
};
thread_local Pool pool;
void clean() { pool=Pool{}; pool.data.fill(0x55); }
struct Fake {
    static constexpr int version=1;
    static void* map(std::size_t n) noexcept { ++pool.maps; return pool.take(pool.mapping,n,true); }
    static void* ordinary(std::size_t n,std::size_t) noexcept { ++pool.heaps; return pool.take(pool.ordinary,n,false); }
    static void release(PageBlock) noexcept { ++pool.closed; }
    static bool small(PageBlock) noexcept { ++pool.small; return pool.huge; }
    static bool discard(PageBlock block) noexcept {
        ++pool.discarded;
        if (pool.discard) std::memset(block.data,0,block.size);
        return pool.discard;
    }
};
enum class Fail { none, null_handle, exception };
template<int Kind>
struct Receiver {
    static constexpr int version=1;
    using Handle=PageBlock;
    PageBlock block{};
    Fail failure{};
    int calls{};
    Handle* adopt(PageBlock x) {
        ++calls;
        if (failure==Fail::exception) throw 7;
        if (failure==Fail::null_handle) return nullptr;
        if constexpr (Kind==1) block=x;
        else block={x.data,x.size,x.alignment,x.kind};
        return &block;
    }
};
using Sink=Receiver<1>;
using Guard=page_detail::Region<Fake>;
using Domain=PageSlot<PageStats,struct LocalDomain>;
using Nested=PageScope<Domain>;
void contracts() {
    struct Bad : Fake { static void* map(std::size_t) { return nullptr; } };
    struct V2 { enum {version=2}; };
    struct Invalid { enum {version=1}; using Handle=int; int adopt(PageBlock) { return 0; } };
    static_assert(!PageMemoryV1<Bad> && !PageMemoryV1<V2> && PageMemoryV1<Fake>);
    static_assert(PageSinkV1<Sink> && PageSinkV1<Receiver<2>> && !PageSinkV1<Invalid>);
    static_assert(!std::is_copy_constructible_v<Guard> && !std::is_copy_assignable_v<Guard>);
    static_assert(std::is_nothrow_move_constructible_v<Guard> && std::is_nothrow_move_assignable_v<Guard>);
    static_assert(std::is_nothrow_destructible_v<Guard> && ScopeV1<Domain>);
    Sink target;
    PageStats stats;
    constexpr auto input=request();
    CHECK(noexcept(publish_pages<A,Fake>(input,stats,target)));
}
void rejects(PageRequest q,E error,PageStats stats={}) {
    clean();
    Sink target;
    const auto initial=stats;
    const auto x=publish_pages<A,Fake>(q,stats,target);
    const auto y=publish_pages<B,Fake>(q,stats,target);
    CHECK(!x && x.error()==error && x==y);
    CHECK(stats==initial && !pool.maps && !pool.heaps && !pool.closed && !target.calls);
}
void sizes() {
    rejects(request(0),E::size);
    rejects(request(bound),E::size);
    rejects(request(top),E::size);
    for (auto align:{0U,1U,3U,9U,24U,129U,2097152U}) rejects(request(1,0,false,align),E::alignment);
    auto q=request(); q.policy.active=false;
    rejects(q,E::inactive);
}
void padding() {
    for (std::size_t a=sizeof(void*);a<=1048576;a*=2) {
        for (std::size_t n=0;n<4097;++n) {
            const auto one=padded_extent<A>(b(2*a),b(n),a);
            CHECK(one && one->count()==2*a+((n+a-1)/a)*a);
            CHECK(one==padded_extent<B>(b(2*a),b(n),a));
        }
    }
    const auto limit=(bound/64)*64;
    CHECK(padded_extent<A>(b(limit-64),b(63),64)==b(limit));
    CHECK(padded_extent<A>(b(limit),b(1),64).error()==E::overflow);
    CHECK(padded_extent<B>(b(0),b(top),64).error()==E::overflow);
    CHECK(padded_extent<A>(b(top-63),b(64),64).error()==E::overflow);
    CHECK(padded_extent<B>(b(4),b(0),64).error()==E::alignment);
    CHECK(padded_extent<B>(b(0),b(1),0).error()==E::alignment);
}
void thresholds() {
    for (Count n : {63U,64U,65U}) for (Count min : std::array<Count,3>{0,64,top})
    for (bool demand : {false,true}) for (bool huge : {false,true}) {
        clean(); pool.huge=huge;
        Sink sink;
        PageStats stats;
        auto result=publish_pages<B,Fake>(request(n,min,demand),stats,sink);
        const bool m=demand || n>=min;
        CHECK(result && *result==&sink.block && sink.calls==1 && is(sink.block,0));
        CHECK(sink.block.kind==(m?K::mapped:K::ordinary));
        CHECK(pool.maps==int(m) && pool.heaps==int(!m) && pool.small==int(m) && pool.closed==0);
        CHECK(stats==PageStats{b(m?n:0),b(m?0:n),Count(m),Count(m&&huge)});
        Fake::release(sink.block);
        CHECK(pool.closed==1);
    }
}
void map_faults() {
    for (Mode fail : {Mode::missing,Mode::odd}) for (bool mandatory : {false,true}) {
        clean(); pool.mapping=fail;
        PageStats stats;
        Sink target;
        auto result=publish_pages<A,Fake>(request(65,0,mandatory),stats,target);
        CHECK(pool.maps==1 && pool.heaps==int(!mandatory) && pool.closed==int(fail==Mode::odd));
        if (mandatory) CHECK(!result && result.error()==E::unavailable && !target.calls && stats==PageStats{});
        else {
            CHECK(result && stats==PageStats{{},b(65)} && is(target.block,0));
            Fake::release(target.block);
            CHECK(pool.closed==1+int(fail==Mode::odd));
        }
    }
}
void heap_faults() {
    for (auto fail : {Mode::missing,Mode::odd}) {
        clean(); pool.ordinary=fail;
        PageStats stats;
        Sink target;
        auto result=publish_pages<B,Fake>(request(32),stats,target);
        CHECK(!result && result.error()==(fail==Mode::missing?E::exhausted:E::bad_pointer));
        CHECK(!pool.maps && pool.heaps==1 && pool.closed==int(fail==Mode::odd) && !target.calls);
        CHECK(stats==PageStats{});
    }
}
void failures() {
    for (auto fail:{Fail::null_handle,Fail::exception}) for (Count n : {32U,64U}) {
        clean();
        PageStats stats{b(128),b(10),1,1};
        const auto initial=stats;
        Sink target; target.failure=fail;
        auto result=publish_pages<A,Fake>(request(n),stats,target);
        CHECK(!result && result.error()==E::publish && initial==stats);
        CHECK(target.calls==1 && pool.closed==1 && pool.maps+pool.heaps==1);
        target.failure=Fail::none;
        auto again=publish_pages<A,Fake>(request(n),stats,target);
        CHECK(again && target.calls==2 && pool.closed==1);
        Fake::release(target.block);
        CHECK(pool.closed==2);
    }
}
void counts() {
    rejects(request(),E::counts,{b(32),{},0,0});
    rejects(request(),E::counts,{{},{},1,0});
    rejects(request(),E::counts,{b(8),{},9,0});
    rejects(request(),E::counts,{b(64),{},1,2});
    rejects(request(1,0,true),E::counts,{{},b(1),0,0});
    rejects(request(),E::overflow,{b(top),b(1),1,0});
    rejects(request(),E::overflow,{b(top-63),{},1,1});
    rejects(request(),E::overflow,{{},b(top),0,0});
    clean(); pool.huge=true;
    PageStats stats{b(top-1),{},top-1,top-1};
    Sink target;
    CHECK(publish_pages<B,Fake>(request(1,0),stats,target));
    CHECK(stats==PageStats{b(top),{},top,top});
    Fake::release(target.block);
    clean();
    stats={{},b(top-1)};
    CHECK(publish_pages<A,Fake>(request(1),stats,target));
    CHECK(stats.fallback.count()==top);
    Fake::release(target.block);
}
void clearing() {
    for (bool mapped : {false,true}) for (bool discard : {false,true}) {
        clean(); pool.discard=discard;
        Sink target;
        PageStats stats;
        CHECK(publish_pages<B,Fake>(request(63,mapped?0:64),stats,target));
        auto block=target.block;
        auto* first=static_cast<unsigned char*>(block.data);
        CHECK(is(block,0));
        clear_pages<Fake>(block,0xff);
        CHECK(is(block,0xff) && pool.discarded==0);
        clear_pages<Fake>(block,0);
        CHECK(is(block,0) && pool.discarded==int(mapped));
        first[62]=0xa1;
        CHECK(first[62]==0xa1 && first[63]==0x55 && first[-1]==0x55);
        Fake::release(block);
    }
}
void moves() {
    clean();
    {
        Guard a{{Fake::map(64),64,64,K::mapped}},b1{{Fake::ordinary(64,64),64,64,K::ordinary}};
        auto* first=a.get().data;
        Guard x{std::move(a)};
        CHECK(!a.get().data && x.get().data==first && !pool.closed);
        b1=std::move(x);
        CHECK(pool.closed==1 && !x.get().data && b1.get().data==first);
        auto* current=&b1;
        b1=std::move(*current);
        CHECK(pool.closed==1 && b1.get().data==first);
        b1.reset(); b1.reset();
        CHECK(pool.closed==2);
    }
    CHECK(pool.closed==2);
}
template<class Add,class Target>
PageStats exercise() {
    clean();
    Target sink;
    PageStats stats;
    Nested scope{&stats};
    for (Count n : {17U,256U}) {
        CHECK(publish_pages<Add,Fake>(request(n),*Domain::get(),sink));
        Fake::release(sink.block);
    }
    CHECK(pool.closed==2);
    return stats;
}
void swaps() {
    PageStats outer;
    {
        Nested scope{&outer};
        CHECK(exercise<A,Sink>()==exercise<B,Receiver<2>>());
        CHECK(exercise<B,Sink>()==PageStats{b(256),b(17),1,0});
        try { Nested disabled{nullptr}; CHECK(!Domain::get()); throw 1; } catch (int) {}
        CHECK(Domain::get()==&outer && outer==PageStats{});
    }
    CHECK(!Domain::get());
}
void system_buffer(Count size,std::size_t align,bool mapped) {
    PageStats stats;
    Sink target;
    const auto result=publish_pages<A,SystemPages>(request(size,top,mapped,align),stats,target);
#if !defined(__linux__) && !defined(_WIN32)
    if (mapped) { CHECK(!result && result.error()==E::unavailable); return; }
#endif
    CHECK(result && (*result)==&target.block);
    auto block=target.block;
    page_detail::Region<SystemPages> owner{block};
    CHECK(block.kind==(mapped?K::mapped:K::ordinary) && block.size==size && page_detail::aligned(block));
    CHECK(is(block,0));
    clear_pages<SystemPages>(block,0xab);
    CHECK(is(block,0xab));
    clear_pages<SystemPages>(block,0);
    CHECK(is(block,0));
    auto* bytes=static_cast<unsigned char*>(block.data);
    bytes[block.size-1]=0x76;
    CHECK(bytes[block.size-1]==0x76);
}
void heaps() {
    for (Count n : {1U,15U,64U,4095U,4096U,4097U,65535U})
        for (std::size_t a : {16U,64U,256U,4096U}) system_buffer(n,a,false);
}
void mappings() {
    for (Count n : {1U,63U,4095U,4096U,4097U,65535U,4194304U,4194305U}) system_buffer(n,64,true);
}
void concurrency() {
    constexpr std::size_t count=8;
    PageStats outer;
    Nested master{&outer};
    std::barrier gate{static_cast<std::ptrdiff_t>(count)};
    std::array<int,count> seen{};
    std::array<PageBlock,count> delivery{};
    {
        std::array<std::jthread,count> threads;
        for (std::size_t i=0;i<count;++i) threads[i]=std::jthread([&,i]{
            bool ok=!Domain::get();
            PageStats own;
            Nested nested{&own};
            gate.arrive_and_wait();
            for (std::size_t j=0;j<64;++j) {
                Sink sink;
                const auto q=request(4097,(i+j)%2==0?0:top);
                const auto value=publish_pages<B,SystemPages>(q,*Domain::get(),sink);
                if (!value) return;
                clear_pages<SystemPages>(sink.block,static_cast<std::uint8_t>(i+1));
                ok=ok && is(sink.block,static_cast<std::uint8_t>(i+1));
                if (j==63) delivery[i]=sink.block;
                else SystemPages::release(sink.block);
                if (ok && Domain::get()==&own && own.mapped.count()+own.fallback.count()==4097*(j+1)) ++seen[i];
            }
        });
    }
    CHECK(outer==PageStats{} && Domain::get()==&outer);
    for (std::size_t i=0;i<count;++i) {
        CHECK(seen[i]==64 && is(delivery[i],static_cast<std::uint8_t>(i+1)));
        SystemPages::release(delivery[i]);
    }
}
void run(int id) {
    constexpr std::array<void(*)(),14> tasks{contracts,sizes,padding,thresholds,map_faults,heap_faults,failures,
        counts,clearing,moves,swaps,heaps,mappings,concurrency};
    tasks.at(static_cast<std::size_t>(id-1))();
}
}
int main(int argc,char** argv) { return test::run(argc,argv,14,run); }

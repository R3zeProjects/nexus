#include "nexus_next/admission.hpp"
#include "history_fixture.hpp"
#include "assertions.hpp"
#include <array>
#include <barrier>
#include <thread>

namespace {
using namespace fixture;
Response answer(Id i,int limit=2) {return {{i},{3},"X","length",limit};}
Raw raw(std::size_t n,std::size_t size=64) {return {TextIds(n,1),Image(size,3),0};}
void contracts() {
    struct NotAProvider {};
    static_assert(PrefixV1<ScalarPrefix> && PrefixV1<BlockPrefix> && HashV1<Hash>);
    static_assert(!PrefixV1<NotAProvider> && !HashV1<NotAProvider>);
    CHECK(A::version==B::version && A::version==1);
    CHECK(A(ample,8).metadata_bytes()==sizeof(A)+8*sizeof(Cut));
}
void exact_answers() {
    Answers a(4096);
    auto old=answer(1);
    a.store(old);
    CHECK(!a.get({1},1) && !a.get({1,1},2) && !a.get({},2));
    CHECK(a.get({1},2) && a.get({1},2)->text=="X");
    auto next=answer(1); next.text=std::string{"a\0b",3};
    a.store(next);
    CHECK(a.get({1},2)->text==next.text && a.size()==1 && a.bytes()==next.bytes());
    a.store(answer(1,3));
    CHECK(a.get({1},3) && a.get({1},2) && a.size()==2);
}
void lru() {
    Answers a(ample);
    for (Id i=0;i<128;++i) a.store(answer(i));
    CHECK(a.size()==128 && a.get({0},2));
    a.store(answer(128));
    CHECK(a.get({0},2) && !a.get({1},2) && a.size()==128);
    for (Id i=2;i<=128;++i) CHECK(a.get({i},2));
    CHECK(a.bytes()==128*answer(1).bytes());
}
void answer_cost() {
    const auto bytes=answer(1).bytes();
    Answers zero(0),small(bytes-1),exact(bytes);
    for (auto* a:{&zero,&small,&exact}) a->store(answer(1));
    CHECK(!zero.bytes() && !small.bytes() && exact.bytes()==bytes);
    auto extra=answer(1); extra.output.reserve(500); extra.text.reserve(2048);
    exact.store(std::move(extra));
    CHECK(exact.bytes()==bytes && exact.get({1},2));
    exact.store(answer(2));
    CHECK(!exact.get({1},2) && exact.get({2},2));
    exact.clear();
    CHECK(!exact.size() && !exact.bytes() && !exact.get({2},2));
}
void raw_chain() {
    for (std::size_t slots:{1U,2U,5U}) {
        Snapshots cache(8192,slots);
        for (std::size_t n=1;n<40;++n) {
            CHECK(cache.reserve(n,64) && cache.commit(raw(n)));
            CHECK(cache.size()==std::min(n,slots) && cache.bytes()<=8192);
            CHECK(cache.full_bytes()==64*cache.size() && cache.best()->ids.size()==n);
        }
        cache.filter({1,5});
        CHECK(slots==1 ? cache.size()==0 : cache.size()==1 && cache.best()->ids.size()==1);
        cache.clear();
        CHECK(!cache.bytes() && !cache.full_bytes() && !cache.best());
    }
}
void raw_admission() {
    Snapshots a(300,2);
    CHECK(!a.reserve(0,1) && !a.reserve(5,0) && !a.reserve(1,max_bytes) && !a.reserve(max_bytes,1));
    CHECK(!Snapshots(300,0).enabled() && !Snapshots(0,8).enabled());
    CHECK(!Snapshots(ample,65).reserve(1,1));
    CHECK(a.commit(raw(1)) && a.commit(raw(2)));
    auto used=a.bytes();
    CHECK(a.reserve(3,64) && !a.reserve(3,280));
    auto branch=raw(3); branch.ids.front()=7;
    CHECK(!a.commit(std::move(branch)) && !a.commit(raw(2)));
    auto broad=raw(3); broad.state.reserve(1000);
    CHECK(!a.commit(std::move(broad)));
    CHECK(used==a.bytes() && a.size()==2 && a.best()->ids.size()==2);
}
void raw_filter() {
    Snapshots a(8192,8);
    for (std::size_t n=1;n<=8;++n) CHECK(a.commit(raw(n)));
    a.filter(TextIds(6,1));
    CHECK(a.size()==5 && a.best()->ids.size()==5);
    a.filter({1,1,0,1});
    CHECK(a.size()==2 && a.best()->ids.size()==2);
    a.filter({1});
    CHECK(!a.size() && !a.best());
}
void projection() {
    for (bool ext:{false,true}) for (bool cols:{false,true}) {
        const auto src=encode(20,ext,cols,19);
        for (std::uint32_t n=1;n<=20;++n) {
            const auto expect=encode(n,ext,cols);
            Image out(expect.size());
            const auto wrote=copy_prefix(src,20,n,out),same=compare_prefix(src,20,n,expect);
            CHECK(wrote && same && out==expect);
            CHECK(wrote->consumed==src.size()-19 && same->written==expect.size());
            out.pop_back();
            CHECK(!copy_prefix(src,20,n,out));
        }
    }
}
void bad_shapes() {
    const auto src=encode(4,true,true);
    const auto dst=encode(2,true,true);
    for (std::size_t n=0;n<src.size();++n) CHECK(!compare_prefix(BytesView{src}.first(n),4,2,dst));
    for (const std::size_t k:{0U,4U,8U,12U,16U,20U,36U,112U,116U,132U}) {
        auto wrong=src;
        wrong[k]=255;
        CHECK(!compare_prefix(wrong,4,2,dst));
    }
    auto wide=src;
    std::fill_n(wide.begin()+132,8,std::uint8_t{255});
    Image buf(2000);
    CHECK(!copy_prefix(wide,4,2,buf) && !copy_prefix(src,4,0,buf));
    CHECK(!copy_prefix(src,4,5,buf) && !copy_prefix(src,max_bytes,1,buf));
    CHECK(!copy_prefix(encode(1),1,1,buf));
}
void delta_limits() {
    A a(ample,8192);
    CHECK(!A(ample,0).fits(1,1) && !A(ample,8193).fits(1,1) && !A(0,2).fits(1,1));
    CHECK(A(ample,max_bytes).metadata_bytes()==max_bytes);
    CHECK(!a.fits(max_bytes,4) && !a.fits(2,max_bytes) && !a.fits(0,1) && a.fits(1,1));
    CHECK(!a.fits(max_tokens+1,1) && A(8*ample,8).fits(max_tokens,1));
    auto item=encode(1);
    auto space=a.metadata_bytes()+sizeof(Id)+item.capacity();
    CHECK(A(space,8192).fits(1,item.capacity()) && !A(space-1,8192).fits(1,item.capacity()));
    Image empty; empty.reserve(100);
    CHECK(!a.append({1},std::move(empty),ample));
    const auto room=8192*sizeof(Cut)+sizeof(Id);
    CHECK(!a.append({1},std::move(item),room-1) && !item.empty() && !a.size());
    CHECK(a.append({1},std::move(item),room) && item.empty());
    CHECK(!a.append({1},encode(1),ample) && a.already_recorded({1}));
    CHECK(!a.append({1,1},encode(2),7) && a.size()==1);
}
template<class Store>
void chain() {
    for (bool ext:{false,true}) for (bool cols:{false,true}) {
        Store data(ample,30);
        std::size_t logical=0;
        Image scratch;
        for (std::size_t n=1;n<=30;++n) {
            auto value=encode(n,ext,cols,n+3);
            logical+=value.size();
            CHECK(data.append(TextIds(n,2),std::move(value),ample));
            CHECK(n==1 ? value.empty() : value==encode(n-1,ext,cols,n+2));
            CHECK(data.size()==n && data.full_bytes()==logical && data.bytes()<=ample);
            CHECK(data.find(TextIds(n,2))==n-1 && data.find(TextIds(n+1,2))==n);
            CHECK(!data.find({}) && !data.find({2}) && !data.find({3}));
            if (n>1) CHECK(data.marginal_bytes()==sizeof(Cut)+4+data.latest_bytes()-encode(n-1,ext,cols).size());
        }
        for (std::size_t n=1;n<=30;++n) {
            const auto* state=data.read(n,scratch,ample);
            CHECK(state && *state==encode(n,ext,cols,n+3) && data.count(n)==n);
        }
        CHECK(data.tail_bytes()>=29 && data.largest_restore()==encode(29,ext,cols,32).size());
        CHECK(!data.read(0,scratch,ample) && !data.read(31,scratch,ample) && !data.count(31));
        data.clear();
        CHECK(!data.size() && !data.bytes() && !data.full_bytes() && !data.latest_bytes());
    }
}
void chains() {chain<A>(); chain<B>();}
void branches() {
    A a(ample,10);
    CHECK(a.append({1},encode(1),ample));
    CHECK(a.append({1,2},encode(2),ample));
    CHECK(a.append({3,2,1},encode(3),ample) && a.size()==1 && !a.find({1,2,3}));
    auto different=encode(4);
    different[16+4*12+16+12]^=1;
    CHECK(a.append({3,2,1,5},std::move(different),ample) && a.size()==1);
    CHECK(a.find({3,2,1,5,6})==1 && !a.find({3,2,1,9}));
}
void eviction() {
    for (std::size_t slots:{1U,2U,5U}) {
        B a(8192,slots);
        Image scratch;
        for (std::size_t n=1;n<55;++n) {
            CHECK(a.append(TextIds(n,1),encode(n,true,true,100),ample));
            CHECK(a.size()==std::min(slots,n) && a.bytes()<=8192);
            CHECK(a.count(1)==(slots==1 ? n : 1));
            const auto* root=a.read(1,scratch,8192);
            CHECK(root && *root==encode(a.count(1),true,true,100));
        }
    }
    A low(600,2);
    CHECK(low.append({1},encode(1,false,false,200),ample));
    CHECK(low.append({1,2},encode(2,false,false,200),ample) && low.size()==1);
    CHECK(low.append({1,2,3},encode(3),3*sizeof(Id)) && low.size()==1);
}
void opaque() {
    B a(ample,4);
    CHECK(a.append({3},Image{7,6,5},ample));
    CHECK(a.append({3,3},Image{9,9,9},ample) && a.size()==1);
    Image scratch;
    CHECK(*a.read(1,scratch,0)==Image{9,9,9});
    CHECK(a.append({3,3,3},encode(3),ample) && a.size()==1);
    CHECK(a.append({3,3,3,3},encode(4),ample) && a.size()==2);
    CHECK(*a.read(1,scratch,ample)==encode(3));
}
void restore_room() {
    A a(ample,4);
    Image scratch;
    CHECK(a.append({2},encode(1),ample) && a.append({2,3},encode(2),ample));
    const auto need=a.largest_restore();
    CHECK(need==encode(1).size() && !a.read(1,scratch,need-1) && scratch.empty());
    CHECK(a.read(1,scratch,need)==&scratch && scratch==encode(1));
    const auto* latest=a.read(2,scratch,0);
    CHECK(latest && latest!=&scratch && *latest==encode(2));
    // Deliberately change a byte in the new module's in-process fixture only.
    auto& local=const_cast<Image&>(*latest);
    local[0]^=1;
    CHECK(!a.read(2,scratch,0) && !a.read(1,scratch,ample));
}
struct ThrowHash:Hash {
    static inline bool failed=false;
    static std::uint64_t of(BytesView x) {
        if (failed) throw std::bad_alloc();
        return Hash::of(x);
    }
};
void prepare_failure() {
    Archive<ScalarPrefix,ThrowHash> a(ample,8);
    CHECK(a.append({1},encode(1),ample));
    auto data=encode(2); const auto cost=a.bytes();
    ThrowHash::failed=true;
    bool caught=false;
    try {(void)a.append({1,2},std::move(data),ample);} catch (const std::bad_alloc&) {caught=true;}
    ThrowHash::failed=false;
    CHECK(caught && !data.empty() && a.size()==1 && a.bytes()==cost);
    Image scratch;
    CHECK(*a.read(1,scratch,0)==encode(1) && a.append({1,2},std::move(data),ample));
}
void shared() {
    for (std::size_t n=0;n<=128;++n) {
        TextIds a(n,1);
        for (std::size_t i=0;i<=n;++i) {
            TextIds b(n+1,1);
            b[i]=2;
            CHECK(ScalarPrefix::shared(a,b)==i && BlockPrefix::shared(b,a)==i);
            b.resize(i);
            CHECK(ScalarPrefix::shared(b,a)==i && BlockPrefix::shared(a,b)==i);
        }
    }
}
void separate() {
    A a(ample,16); Answers out(ample); Snapshots raw_store(ample,16);
    for (std::size_t n=1;n<16;++n) {
        TextIds key(n,1); auto value=encode(n);
        CHECK(a.append(key,Image{value},ample) && raw_store.commit({key,value,0}));
        out.store({key,{2},"Y","length",1});
        auto next=key; next.push_back(1);
        CHECK(out.get(key,1) && raw_store.best()->ids.size()==a.count(a.find(next)));
    }
    Image scratch;
    CHECK(raw_store.full_bytes()==a.full_bytes() && *a.read(a.size(),scratch,0)==raw_store.best()->state);
    out.clear();
    CHECK(!out.bytes() && a.size()==15 && raw_store.size()==15);
}
void series() {
    for (std::size_t cap:{1500U,2000U,4096U,65536U}) for (std::size_t slots:{1U,2U,7U,11U}) {
        A first(cap,slots); B second(cap,slots);
        Image scratch,tmp;
        const auto state=[](std::size_t i){return encode(i,true,true,(i*17)%137);};
        for (std::size_t n=1;n<=65;++n) {
            TextIds ids(n,4);
            CHECK(first.append(ids,state(n),ample)==second.append(ids,state(n),ample));
            CHECK(first.bytes()==second.bytes() && first.bytes()<=cap && first.size()<=slots);
            std::size_t total=0;
            for (std::size_t i=1;i<=first.size();++i) {
                const auto expect=state(first.count(i));
                auto* x=first.read(i,scratch,cap); auto* y=second.read(i,tmp,cap);
                CHECK(x && y && *x==expect && *y==expect);
                total+=expect.size();
            }
            CHECK(first.full_bytes()==total && second.full_bytes()==total);
        }
    }
}
void parallel() {
    constexpr std::size_t count=8;
    std::barrier start{static_cast<std::ptrdiff_t>(count)};
    std::array<bool,count> good{};
    {
        std::array<std::jthread,count> threads;
        for (std::size_t k=0;k<count;++k) threads[k]=std::jthread([&,k]{
            B archive(ample,15); Image scratch;
            start.arrive_and_wait();
            bool ok=true;
            for (std::size_t i=1;i<=48;++i) {
                TextIds key(i,static_cast<Id>(k));
                ok=ok && archive.append(key,encode(i,false,true,k),ample);
                key.push_back(99);
                const auto index=archive.find(key);
                const auto* p=archive.read(index,scratch,ample);
                ok=ok && p && *p==encode(i,false,true,k);
            }
            good[k]=ok && archive.size()==15;
        });
    }
    for (auto x:good) CHECK(x);
}
void run(int id) {
    constexpr std::array<void(*)(),20> tasks{contracts,exact_answers,lru,answer_cost,raw_chain,raw_admission,
        raw_filter,projection,bad_shapes,delta_limits,chains,branches,eviction,opaque,restore_room,
        prepare_failure,shared,separate,series,parallel};
    tasks.at(static_cast<std::size_t>(id-1))();
}
}
int main(int argc,char** argv) {return test::run(argc,argv,20,run);}

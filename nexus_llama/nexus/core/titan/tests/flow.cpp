#include "nexus_next/flow.hpp"
#include "assertions.hpp"
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace nexus::next::v1::flow;
constexpr auto huge=std::numeric_limits<std::size_t>::max();
using A=Planner<Remainder>;
using B=Planner<Quotient>;
template<class F>
void fails(std::string_view expected,F&& op) {
    try {op();} catch (const std::exception& e) {CHECK(expected==e.what());return;}
    CHECK(false);
}
void require(bool ok) {
    if (!ok) throw std::runtime_error("bad_transfer");
}
struct Counts {unsigned attempts{},created{},released{},fail{};bool throws{};};
struct Item {
    Counts* owner;
    unsigned serial;
    Span contents{};
    Item(Counts& count,unsigned id):owner(&count),serial(id) {++count.created;}
    ~Item() {++owner->released;}
    Item(const Item&)=delete;
    Item& operator=(const Item&)=delete;
};
struct Factory {
    static constexpr int version=1;
    using Slot=Item;
    using Context=Counts;
    using Handle=std::unique_ptr<Item>;
    Handle open(Counts* owner) const {
        if (++owner->attempts==owner->fail) {
            if (owner->throws) throw std::runtime_error("factory_failed");
            return {};
        }
        return std::make_unique<Item>(*owner,owner->attempts);
    }
};
struct Alternative:Factory {
    struct Free {void operator()(Item* p) const noexcept {delete p;}};
    using Handle=std::unique_ptr<Item,Free>;
    Handle open(Counts* owner) const {return Handle(new Item(*owner,++owner->attempts));}
};
using Pool=Arena<Factory>;
struct Bad:Factory {static constexpr int version=2;};
struct Empty:Remainder {static Span next(Range r) {return {r.first,0,false};}};
struct InvalidRule:Remainder {static constexpr int version=0;};
void noop(std::size_t,Span) {}
void contracts() {
    static_assert(FactoryV1<Factory> && FactoryV1<Alternative> && !FactoryV1<Bad>);
    static_assert(SpanV1<Remainder> && SpanV1<Quotient> && !SpanV1<InvalidRule>);
    static_assert(!std::is_copy_constructible_v<Pool> && !std::is_move_constructible_v<Pool>);
    static_assert(!std::is_copy_constructible_v<Pool::Lease> &&
                  std::is_nothrow_move_constructible_v<Pool::Lease>);
    for (const auto& range:{Range{0,2,0,1},Range{3,2,1,1}}) {
        fails("invalid_input_span",[&]{(void)Remainder::next(range);});
        fails("invalid_input_span",[&]{(void)Quotient::next(range);});
        fails("invalid_input_flow",[&]{(void)run<Remainder>(range,2,noop,noop);});
        fails("invalid_flow_policy",[&]{(void)A{}.decide(2,range,minimum_room);});
    }
    for (auto slots:{0U,5U}) fails("invalid_input_flow",[&]{(void)run<Remainder>({1,1,1},slots,noop,noop);});
    CHECK(run<Quotient>({2,2,1},4,noop,noop)==Stats{});
    fails("invalid_input_span",[]{(void)Remainder::next({2,2,1});});
    fails("invalid_input_span",[]{(void)run<Empty>({0,2,1},1,noop,noop);});
}
void grid() {
    for (std::size_t total=1;total<25;++total) for (std::size_t first=0;first<total;++first)
        for (std::size_t batch=1;batch<=15;++batch) for (std::size_t stride=0;stride<=13;++stride) {
            Range r{first,total,batch,stride};
            unsigned ends=0;
            while (r.first<total) {
                std::size_t cursor=r.first;
                do {++cursor;} while (cursor<total && cursor-r.first<batch && (!stride || cursor%stride));
                const Span want{r.first,cursor-r.first,cursor==total};
                CHECK(Remainder::next(r)==want && Quotient::next(r)==want);
                ends+=want.last;
                r.first=cursor;
            }
            CHECK(ends==1);
        }
}
void borders() {
    for (auto first:{huge-100,huge-19,huge-2,huge-1}) for (auto s:{huge,huge-1,huge/2,huge/3,std::size_t{2}}) {
        for (auto b:{huge,huge-1,std::size_t{7}}) {
            const Range r{first,huge,b,s};
            const auto part=Remainder::next(r);
            CHECK(Quotient::next(r)==part && part.count<=huge-first && part.count && part.first==first);
            CHECK(part.first+part.count==huge || (part.first+part.count)%s==0 || part.count==b);
        }
    }
    const auto full=run<Quotient>({0,huge,huge,huge},4,noop,noop);
    CHECK(full.slots==1 && full.batches==1 && full.live_ids_peak==huge);
    const auto two=run<Remainder>({huge-3,huge,2,0},4,noop,noop);
    CHECK(two.slots==4 && two.batches==2 && two.live_ids_peak<=3);
}
void is(Plan plan,std::size_t slots,std::string_view reason="") {
    CHECK(plan.slots==slots);
    CHECK(reason.empty()?plan.reason==nullptr:reason==plan.reason);
}
void plans() {
    A a;
    for (int bad:{-2,5,std::numeric_limits<int>::min(),std::numeric_limits<int>::max()})
        fails("invalid_flow_policy",[&]{(void)a.decide(bad,{0,10,5},0);});
    for (int mode:{-1,0,1,2,3,4}) is(a.decide(mode,{2,2,5000},0),0,"bypass");
    is(a.decide(0,{0,100,6},0),0,"bypass");
    is(a.decide(1,{0,100,6},0),1);
    is(a.decide(2,{2,5,5000},0),1,"single_batch");
    is(a.decide(automatic,{2,5,5000,3},0),1,"batch_guard");
    is(a.decide(automatic,{2,5,16,5},0),1,"single_batch");
    is(a.decide(automatic,{2,5,16,3},minimum_room),1,"checkpoint_grid");
}
void capacity() {
    B p;
    for (unsigned n:{2U,3U,4U}) {
        const auto limit=4096U/n;
        const auto slots=static_cast<int>(n);
        for (auto room:{minimum_room,minimum_room+1}) is(p.decide(slots,{0,10000,limit},room),n);
        is(p.decide(slots,{0,10000,limit},minimum_room-1),1,"headroom_guard");
        is(p.decide(slots,{0,10000,limit+1},0),1,"batch_guard");
    }
    is(p.decide(automatic,{1,22,7},minimum_room),1,"short_prompt");
    is(p.decide(automatic,{1,23,7},minimum_room),1,"compute_bound_or_cold");
    is(p.decide(automatic,{0,22,7,3},0),1,"headroom_guard");
    is(p.decide(4,{1,huge,huge-2},minimum_room),1,"batch_guard");
}
void sample(A& a,std::size_t ids,unsigned count,std::uint64_t pack=150000,std::uint64_t submit=7500000) {
    for (unsigned i=0;i<count;++i) a.record(ids,1,1,{pack,submit,0,0,ids});
}
void learning() {
    const auto mode=[](const A& p){return p.decide(automatic,{0,6,1},minimum_room).slots;};
    for (auto pack:{149999U,150000U,150001U}) for (auto compute:{7499999U,7500000U,7500001U}) {
        A p;
        sample(p,6,2,pack,compute);CHECK(mode(p)==1);
        sample(p,6,1,pack,compute);
        CHECK(mode(p)==(pack>=150000 && 50U*pack>=compute ? 2U:1U));
        sample(p,6,1,1000,1000);CHECK(mode(p)==1);
        sample(p,6,2);CHECK(mode(p)==1);
        sample(p,6,1);CHECK(mode(p)==2);
    }
    A p;
    for (int i=0;i<4;++i) {
        p.record(6,1,1,{200000,1,0,0,5});
        p.record(6,1,1,{200000,0,0,0,6});
        p.record(6,1,1,{0,1,0,0,6});
        p.record(6,1,5,{200000,1,0,0,6});
        p.record(6,0,1,{200000,1,0,0,6});
        p.record(6,1,0,{200000,1,0,0,6});
        p.record(0,1,1,{200000,1,0,0,0});
        for (int requested:{0,1,2,3,4}) p.completed(requested,{0,6,1},false,{1,6},{200000,1,0,0,6});
        p.completed(-1,{0,6,1},true,{1,6},{200000,1,0,0,6});
        p.completed(-1,{0,6,1,1},false,{1,6},{200000,1,0,0,6});
        p.completed(-1,{0,6,1},false,{1,3},{200000,1,0,0,6});
    }
    CHECK(mode(p)==1);
    for (int i=0;i<3;++i) p.completed(-1,{3,9,1},false,{1,6},{200000,1,0,0,6});
    CHECK(mode(p)==2);
}
void buckets() {
    A p;
    const auto mode=[&p](std::size_t ids){return p.decide(-1,{0,ids,1},minimum_room).slots;};
    sample(p,7,3);CHECK(mode(7)==2 && mode(8)==1 && mode(31)==1 && mode(32)==1);
    sample(p,8,3);CHECK(mode(7)==2 && mode(8)==2 && mode(31)==2 && mode(32)==1);
    sample(p,32,3);CHECK(mode(32)==2);
    for (int i=0;i<8;++i) {
        CHECK(mode(8)==2);p.record(8,1,2,{20,40,0,0,8});
    }
    CHECK(mode(8)==1 && mode(31)==1 && mode(32)==2);
    for (unsigned i=0;i<100000;++i) p.record(8,1,2,{20,40,0,0,8});
    CHECK(mode(8)==1);
    sample(p,8,1);CHECK(mode(8)==2);
}
void arena() {
    Counts c;
    Pool p;
    fails("flow_context",[&]{(void)p.begin(nullptr,1);});
    for (auto n:{0U,5U}) fails("flow_arena_size",[&]{(void)p.begin(&c,n);});
    for (auto [total,made]:{std::pair{1U,1U}, {4U,3U},{2U,0U},{2U,0U},{1U,0U}}) {
        auto slot=p.begin(&c,total);
        CHECK(slot.size()==total && slot.created()==made);
        CHECK(slot.get(0)->serial==1);
        CHECK(c.created-c.released==total);
        fails("flow_slot_index",[&]{(void)slot.get(total);});
    }
    p.drop();p.drop();
    CHECK(c.created==4 && c.released==4);
}
void rollback() {
    for (auto throws:{false,true}) for (unsigned pos=1;pos<=4;++pos) {
        Counts first,second;
        Pool p;
        {auto lease=p.begin(&first,2);CHECK(lease.created()==2);}
        second.fail=pos;second.throws=throws;
        bool rejected=false;
        try {(void)p.begin(&second,4);}
        catch (const std::bad_alloc&) {rejected=!throws;}
        catch (const std::runtime_error& e) {rejected=throws && std::string_view(e.what())=="factory_failed";}
        CHECK(rejected && !first.released && second.created==second.released);
        {auto lease=p.begin(&first,2);CHECK(lease.created()==0 && lease.get(1)->serial==2);}
        {auto lease=p.begin(&second,4);CHECK(lease.created()==4 && lease.get(0)->owner==&second);}
        CHECK(first.released==2);
        p.drop();
        CHECK(second.released==second.created);
    }
}
void lease() {
    Counts c;
    Pool a,b;
    try {
        auto first=a.begin(&c,1);
        auto other=b.begin(&c,2);
        auto moved=std::move(first);
        CHECK(first.size()==0 && !first.created() && moved.size()==1);
        fails("flow_slot_index",[&]{(void)first.get(0);});
        fails("flow_arena_busy",[&]{a.drop();});
        fails("flow_arena_busy",[&]{(void)a.begin(&c,1);});
        other=std::move(moved);
        b.drop();
        CHECK(c.released==2 && other.get(0)->serial==1 && moved.size()==0);
        throw std::runtime_error("release");
    } catch (const std::runtime_error& e) {CHECK(std::string_view(e.what())=="release");}
    a.drop();
    CHECK(c.created==c.released);
}
void synchronous() {
    unsigned called=0;
    const auto id=std::this_thread::get_id();
    auto call=[&](std::size_t slot,Span){require(slot==0 && std::this_thread::get_id()==id);++called;};
    CHECK(run<Remainder>({6,6,6},1,call,call)==Stats{} && called==0);
    CHECK(run<Remainder>({2,20,6},1,call,call)==Stats{1,3,1,0,6} && called==6);
    CHECK(run<Quotient>({2,5,6},4,call,call)==Stats{1,1,1,0,3} && called==8);
}
struct Outcome {
    Stats stats;
    std::vector<Span> parts;
};
template<SpanV1 Rule,FactoryV1 Maker=Factory>
Outcome path(Range r,std::size_t slots) {
    Counts c;
    Outcome actual;
    const auto caller=std::this_thread::get_id();
    auto next=r.first;
    std::atomic<std::size_t> prepared=0;
    std::array<std::atomic<bool>,4> taken{};
    {
        Arena<Maker> pool;
        auto lease=pool.begin(&c,slots);
        const bool overlap=slots>1 && r.first<r.total && !Remainder::next(r).last;
        actual.stats=run<Rule>(r,slots,[&](std::size_t i,Span piece){
            require((std::this_thread::get_id()!=caller)==overlap);
            require(i<slots && !taken[i].exchange(true));
            lease.get(i)->contents=piece;
            ++prepared;
        },[&](std::size_t i,Span piece){
            require(std::this_thread::get_id()==caller && taken.at(i).load());
            require(piece.first==next && lease.get(i)->contents==piece);
            require(i==actual.parts.size()%slots);
            require(piece.count && piece.count<=r.batch && piece.count<=r.total-next);
            if (r.stride) require(piece.count<=r.stride-next%r.stride);
            if (actual.parts.size()%7U==0U) std::this_thread::yield();
            next+=piece.count;
            require(piece.last==(next==r.total) && lease.get(i)->contents==piece);
            actual.parts.push_back(piece);
            require(taken[i].exchange(false));
        });
    }
    require(c.released==c.created && c.created==slots);
    const auto& s=actual.stats;
    require(next==r.total && s.batches==actual.parts.size() && prepared.load()==s.batches);
    require(s.blocked<=s.batches && s.high_water<=slots && s.live_ids_peak<=r.batch*slots);
    for (const auto& owned:taken) require(!owned.load());
    return actual;
}
void parallel() {
    for (std::size_t cap=2;cap<=4;++cap) {
        for (auto stride:{0U,13U,31U,1U}) {
            const auto o=path<Remainder>({5,2008,23,stride},cap);
            CHECK(o.stats.slots==cap && o.stats.high_water>0 && o.stats.live_ids_peak>0);
            CHECK(o.parts.front().first==5 && o.parts.back().last);
        }
    }
}

class Signal {
    std::mutex guard_;
    std::condition_variable cv_;
    bool set_{};
public:
    void fire() noexcept {
        {std::lock_guard lock(guard_);set_=true;}
        cv_.notify_all();
    }
    void wait() {
        std::unique_lock lock(guard_);
        require(cv_.wait_for(lock,std::chrono::seconds(4),[&]{return set_;}));
    }
};
Stats blocked(std::size_t cap,bool fail,std::size_t& read) {
    Signal full;
    return run<Remainder>({0,117,1},cap,noop,[&](std::size_t,Span part){
        if (part.first==10) {
            full.wait();
            if (fail) throw std::runtime_error("consumer_cancelled");
        }
        ++read;
    },[&](std::size_t end,std::size_t begin) noexcept {
        if (begin==10 && end==begin+cap) full.fire();
    });
}
void stall() {
    for (unsigned cap:{2U,3U,4U}) {
        std::size_t read=0;
        const auto info=blocked(cap,false,read);
        CHECK(read==117 && info.blocked>0 && info.high_water==cap && info.live_ids_peak==cap);
    }
}
void prepare_error() {
    for (auto slots:{1U,2U,3U,4U}) for (auto fail:{0U,9U,18U}) {
        std::size_t read=0;
        fails("producer_failed",[&]{
            (void)run<Quotient>({0,19,1},slots,[&](std::size_t,Span s){
                if (s.first==fail) throw std::runtime_error("producer_failed");
            },[&](std::size_t,Span s){require(s.first==read);++read;});
        });
        CHECK(read<=fail && (slots!=1 || read==fail));
        CHECK(path<Remainder>({0,19,1},slots).stats.batches==19);
    }
}
void consume_error() {
    for (unsigned cap:{2U,3U,4U}) {
        std::size_t read=0;
        fails("consumer_cancelled",[&]{(void)blocked(cap,true,read);});
        CHECK(read==10);
        CHECK(path<Quotient>({0,23,1},cap).stats.batches==23);
    }
    fails("consumer_cancelled",[]{
        (void)run<Quotient>({0,20,1},1,noop,[](std::size_t,Span){throw std::runtime_error("consumer_cancelled");});
    });
}
void simultaneous() {
    for (auto fail:{false,true}) {
        Signal consuming,prepared;
        std::atomic<unsigned> calls=0;
        std::atomic<bool> ended=false;
        fails("consumer_failed",[&]{
            (void)run<Remainder>({0,100,1},2,[&](std::size_t,Span s){
                ++calls;
                if (s.first==1) {
                    consuming.wait();prepared.fire();
                    ended=true;
                    if (fail) throw std::runtime_error("producer_failed");
                }
            },[&](std::size_t,Span){consuming.fire();prepared.wait();throw std::runtime_error("consumer_failed");});
        });
        CHECK(ended && calls==2);
    }
}
void cuts() {
    for (std::size_t start:{0U,1U,7U,8U,30U}) for (unsigned stride:{1U,7U,29U,128U}) {
        const auto o=path<Quotient>({start,157,12,stride},4);
        std::size_t count=0;
        for (auto item:o.parts) {
            const auto end=item.first+item.count;
            if (end%stride==0) ++count;
            CHECK(item.last || item.count==12 || end%stride==0);
        }
        CHECK(count==157U/stride-start/stride);
    }
}
void replacements() {
    for (auto slots:{1U,2U,3U,4U}) for (auto stride:{0U,7U,25U}) {
        const Range r{3,1049,9,stride};
        const auto a=path<Remainder,Factory>(r,slots);
        const auto b=path<Quotient,Alternative>(r,slots);
        CHECK(a.parts==b.parts && a.stats.batches==b.stats.batches && a.stats.slots==b.stats.slots);
        if (slots==1) CHECK(a.stats==b.stats);
    }
}
void abort_reuse() {
    Counts c;
    {
        Pool owner;
        fails("stop",[&]{
            auto arena=owner.begin(&c,3);
            (void)run<Quotient>({0,32,1},3,
                [&](std::size_t i,Span span){arena.get(i)->contents=span;},
                [&](std::size_t i,Span span){
                    require(arena.get(i)->contents==span);
                    if (span.first==7) throw std::runtime_error("stop");
                });
        });
        {auto retry=owner.begin(&c,2);
         CHECK(!retry.created() && c.released==1);
         const auto s=run<Remainder>({0,77,2},2,
            [&](std::size_t i,Span span){retry.get(i)->contents=span;},
            [&](std::size_t i,Span span){require(retry.get(i)->contents==span);});
         CHECK(s.batches==39);}
        owner.drop();
        CHECK(c.released==3);
        {auto after=owner.begin(&c,2);CHECK(after.created()==2);}
    }
    CHECK(c.released==5 && c.created==5);
}
void concurrent() {
    std::array<unsigned,8> counts{};
    std::barrier start(8);
    {
        std::vector<std::jthread> workers;
        for (std::size_t i=0;i<counts.size();++i) workers.emplace_back([&,i]{
            start.arrive_and_wait();
            for (std::size_t j=0;j<20;++j) {
                const Range r{i,149+j,8,7+j};
                const auto n=1+(i+j)%4;
                const auto a=path<Remainder,Factory>(r,n);
                const auto b=path<Quotient,Alternative>(r,n);
                if (a.parts==b.parts && !a.parts.empty()) ++counts[i];
            }
        });
    }
    for (auto count:counts) CHECK(count==20);
}
void group(int id) {
    constexpr std::array groups{contracts,grid,borders,plans,capacity,learning,buckets,arena,rollback,lease,
        synchronous,parallel,stall,prepare_error,consume_error,simultaneous,cuts,replacements,abort_reuse,concurrent};
    groups.at(static_cast<std::size_t>(id-1))();
}
}
int main(int argc,char** argv) {return test::run(argc,argv,20,group);}

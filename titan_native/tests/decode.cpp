#include "nexus_next/decode.hpp"
#include "assertions.hpp"
#include <barrier>
#include <limits>
#include <string>
#include <thread>
#include <type_traits>
using namespace nexus::next::v1::decode;

namespace {
using A=DecoderV1<Recent>;
using B=DecoderV1<Longest>;
constexpr Id eos=7;
constexpr auto max=std::numeric_limits<std::size_t>::max();
constexpr auto largest=std::numeric_limits<std::uint64_t>::max();
constexpr Program standard(std::size_t limit=8,std::size_t window=3) {
    return {{512,32,32,limit,8},{window,2,0,true,false},Source::raw};
}

template<class Fn>
void fails(std::string_view message,Fn fn) {
    try {fn();} catch (const std::exception& e){CHECK(std::string_view(e.what())==message);return;}
    CHECK(false);
}
enum class Failure {none,skip,wrong,extra,replay,reset,process,clear,publish,short_row,missing,abort_trim};
enum class Trim {ok,denied,bad_pos};
struct Port final:PortV1 {
    Sequence ids,output,script;
    std::size_t base=0,row_start=0,rows=1;
    std::array<float,8> scores{};
    int reset_count=0,traces=0,checks=0,snapshot_count=0,cleared=0,trimmed=0;
    int direct=0,stock_count=0,graphs=0,stop_at=0;
    std::vector<std::size_t> replay_size,steps;
    std::vector<int> source_rows;
    Failure fail=Failure::none;
    Trim trim_result=Trim::ok;
    explicit Port(Sequence history={1,1,1},Sequence response={1},Trim result=Trim::ok):
        ids(std::move(history)),script(std::move(response)),base(ids.size()),trim_result(result) {}
    void start() override {++reset_count;}
    void trace() override {++traces;}
    void poll() override {if (++checks==stop_at) throw std::runtime_error("cancelled");}
    Id value(int row) {
        source_rows.push_back(row);
        if (row>=0 || -row>static_cast<int>(rows)) throw std::logic_error("wrong_row");
        const auto i=row_start+(rows-static_cast<std::size_t>(-row));
        return script.at(std::min(i,script.size()-1));
    }
    Scores logits(int row) override {
        ++direct;
        if (fail==Failure::missing) return {};
        if (fail==Failure::short_row) return Scores{scores}.first(7);
        scores.fill(0.0F);
        scores.at(static_cast<std::size_t>(value(row)))=2.0F;
        return scores;
    }
    Id stock(int row) override {++stock_count;return value(row);}
    Id sampled(int row) override {++graphs;return value(row);}
    bool terminal(Id token) override {return token==eos;}
    void send(Id token) override {
        if (fail==Failure::publish && !output.empty()) throw std::runtime_error("sink_failed");
        if (token==eos) throw std::logic_error("published_eos");
        output.push_back(token);
    }
    void advance(Ids next,bool replay) override {
        if (fail==Failure::process) throw std::runtime_error("capacity");
        if (replay) {
            replay_size.push_back(next.size());
            if (fail==Failure::replay) return;
        } else {
            if (fail==Failure::skip) return;
            row_start=ids.size()-base+1;
            rows=next.size();
            steps.push_back(rows);
        }
        ids.insert(ids.end(),next.begin(),next.end());
        if (fail==Failure::wrong) ++ids.back();
        if (fail==Failure::extra) ids.push_back(1);
    }
    void checkpoint() override {++snapshot_count;}
    std::int64_t trim(std::size_t kept) override {
        ++trimmed;
        if (fail==Failure::abort_trim) throw std::runtime_error("trim_cancelled");
        if (trim_result==Trim::denied) return -1;
        return static_cast<std::int64_t>(kept)-(trim_result==Trim::ok ? 1:0);
    }
    void clear() override {
        ++cleared;
        if (fail==Failure::clear) throw std::bad_alloc();
        if (fail!=Failure::reset) ids.clear();
    }
};

template<class Engine=A>
Report run(Port& backend,Program plan=standard()) {
    return Engine::run(plan,backend.ids,backend);
}

void contracts() {
    static_assert(PickingV1<Recent> && PickingV1<Longest> && !PickingV1<int>);
    static_assert(std::is_abstract_v<PortV1> && !std::is_copy_constructible_v<Port>);
    CHECK(A::version==1 && B::version==1 && PortV1::version==1);
    fails("missing_logits",[]{(void)Recent::pick({});});
    fails("missing_logits",[]{(void)Longest::pick({});});
    const std::array<float,1> single{-10};
    CHECK(Recent::pick(single)==0 && Longest::pick(single)==0);
}

void compare_scores(Scores samples) {
    const auto at=std::max_element(samples.begin(),samples.end(),
        [](float a,float b){return b>a;});
    const auto expect=std::distance(samples.begin(),at);
    CHECK(Recent::pick(samples)==expect);
    CHECK(Longest::pick(samples)==expect);
}
void dimensions() {
    std::vector<float> logits(1031);
    for (std::size_t n=1;n<=logits.size();++n) {
        auto row=std::span<float>{logits}.first(n);
        for (std::size_t i=0;i<n;++i) row[i]=static_cast<float>((i*37+n*13)%127);
        compare_scores(row);
        row[n-1]=999;
        row[n/3]=999;
        compare_scores(row);
        row[0]=999;
        compare_scores(row);
    }
}
void exceptional() {
    constexpr auto inf=std::numeric_limits<float>::infinity();
    constexpr auto nan=std::numeric_limits<float>::quiet_NaN();
    constexpr auto tiny=std::numeric_limits<float>::denorm_min();
    const auto one=[](std::initializer_list<float> row,Id expect) {
        const Scores v{row.begin(),row.size()};
        CHECK(Recent::pick(v)==expect && Longest::pick(v)==expect);
    };
    one({nan,0,1,inf,2,10,inf},0);
    one({-inf,nan,-inf,-0.F,0.F,nan},3);
    one({-inf,nan,inf,-1,inf,inf,inf},2);
    one({-tiny,0,tiny,0,tiny,0},2);
    one({0.F,-0.F,-0.F,-0.F,0.F,-0.F},0);
    one({-inf,-inf,-inf,-inf,-inf},0);
    one({-inf,nan,-1,0,1,nan,2,3,nan,4},9);
}
Candidate both(const Sequence& ids,Id anchor,std::size_t max_extra,std::size_t minimum) {
    const auto x=Recent::propose(ids,anchor,max_extra,minimum);
    const auto y=Longest::propose(ids,anchor,max_extra,minimum);
    CHECK(x.count==y.count && x.ids==y.ids && x.match==y.match);
    return x;
}
void boundaries() {
    CHECK(both({},2,12,2).count==1);
    CHECK(both({1,1},1,2,3).count==1);
    CHECK(both({1,1,1},1,0,2).match==0);
    CHECK(both({1,1},1,max,1).count==1);
    CHECK(both({1,1},1,max,max).count==1);
    const auto full=both(Sequence(64,2),2,max,2);
    CHECK(full.match==16 && full.count==32);
    CHECK(std::ranges::all_of(full.ids,[](auto x){return x==2;}));
}
void priorities() {
    const auto newer=both({1,2,3,7,9,1,2,3,8,1,2},3,3,3);
    CHECK(newer.match==3 && newer.ids[1]==8);
    const auto longer=both({4,1,2,3,7,9,1,2,3,8,4,1,2},3,3,3);
    CHECK(longer.match==4 && longer.ids[1]==7);
    const auto period=both({1,2,3,1,2},3,31,3);
    for (std::size_t i=1;i<period.count;++i) CHECK(period.ids[i]==static_cast<Id>(1+(i-1)%3));
    Sequence edge(4128,9);
    edge[30]=1;edge[31]=2;edge[32]=3;edge[33]=4;
    edge[4126]=1;edge[4127]=2;
    const auto full=both(edge,3,1,3);
    CHECK(full.match==16 && full.ids[1]==4);
    edge[29]=0;
    const auto hit=both(edge,3,1,3);
    CHECK(hit.match==3 && hit.ids[1]==4);
    edge.insert(edge.end()-2,0);
    CHECK(both(edge,3,1,3).count==1);
}

// Independent forward enumeration of all equivalent prefix segments.
Candidate naive(Sequence ids,Id current,std::size_t width,std::size_t minimum) {
    const auto end=ids.size();
    ids.push_back(current);
    Candidate result;
    result.ids[0]=current;
    std::size_t base=end;
    for (std::size_t length=minimum;length<=16 && length<=end;++length) {
        for (std::size_t j=length;j<=end;++j) {
            bool equal=true;
            for (std::size_t k=0;k<length;++k) {
                if (ids[j-length+k]!=ids[ids.size()-length+k]) {equal=false;break;}
            }
            if (equal) {base=j;result.match=length;}
        }
    }
    if (result.match) {
        for (std::size_t i=0;i<width && result.count<result.ids.size();++i)
            result.ids[result.count++]=ids[base+(i%(ids.size()-base))];
    }
    return result;
}

void exhaustive() {
    for (std::size_t n=0;n<11;++n) {
        for (unsigned mask=0;mask<(1U<<n);++mask) {
            Sequence history(n);
            for (std::size_t k=0;k<n;++k) history[k]=static_cast<Id>((mask>>k)&1U);
            for (Id current:{0,1}) for (std::size_t m:{2U,3U,4U,7U,16U}) {
                const auto ref=naive(history,current,17,m);
                const auto actual=both(history,current,17,m);
                CHECK(ref.count==actual.count && ref.match==actual.match && ref.ids==actual.ids);
            }
        }
    }
}
void counters() {
    Attempts attempts;
    for (std::size_t i=1;i<=128;++i) {
        attempts.record(4,0);
        CHECK(attempts.cooldown==std::min<std::size_t>(32,i*2));
    }
    attempts.record(3,2);
    CHECK(!attempts.cooldown && attempts.proposed==515 && attempts.batches==129);
    CHECK(attempts.accepted==2 && attempts.discarded==513);
    for (auto args:{std::pair{0U,0U},std::pair{1U,2U},std::pair{32U,1U}}) {
        fails("invalid_draft",[&]{attempts.record(args.first,args.second);});
        CHECK(attempts.proposed==515 && attempts.batches==129 && attempts.cooldown==0);
    }
    for (auto ptr:{&Attempts::batches,&Attempts::proposed,&Attempts::accepted,&Attempts::discarded}) {
        Attempts rar;
        rar.*ptr=largest;
        fails("draft_counter_overflow",[&]{rar.record(3,1);});
        CHECK(rar.*ptr==largest && (ptr==&Attempts::batches || !rar.batches));
    }
}
void invalid() {
    Port p;
    const auto check=[&](Program plan,std::string_view reason){fails(reason,[&]{(void)run(p,plan);});};
    auto cfg=standard();
    cfg.geometry.context=max;check(cfg,"invalid_limits");
    cfg=standard(0,0);check(cfg,"invalid_limits");
    cfg=standard(512,0);check(cfg,"invalid_limits");
    cfg=standard(510);check(cfg,"context_exceeded");
    cfg=standard(509);CHECK(cfg.admit(3));
    fails("context_exceeded",[&]{(void)cfg.admit(max);});
    fails("invalid_limits",[&]{(void)cfg.admit(0);});
    cfg=standard();cfg.geometry.micro=0;check(cfg,"invalid_batch_geometry");
    cfg=standard();cfg.geometry.batch=31;check(cfg,"invalid_batch_geometry");
    cfg=standard();cfg.geometry.batch=513;check(cfg,"invalid_batch_geometry");
    cfg=standard();cfg.geometry.context=1U<<20U;cfg.geometry.batch=65537;check(cfg,"invalid_batch_geometry");
    cfg=standard();cfg.geometry.vocabulary=max;check(cfg,"invalid_vocabulary");
    cfg.geometry.vocabulary=0;check(cfg,"invalid_vocabulary");
    cfg=standard();cfg.source=static_cast<Source>(42);check(cfg,"invalid_sampler");
    cfg=standard();cfg.draft.minimum=1;check(cfg,"invalid_draft");
    cfg.draft.minimum=17;check(cfg,"invalid_draft");
    cfg=standard(8,32);check(cfg,"invalid_draft");
    cfg=standard();cfg.geometry.micro=3;check(cfg,"verify_window_exceeds_ubatch");
    cfg=standard();cfg.draft.snapshots=true;check(cfg,"draft_conflicts_with_decode_checkpoints");
    CHECK(!p.reset_count && !p.traces && !p.checks && p.ids.size()==3 && p.output.empty());
}
void permission() {
    auto plan=standard();
    plan.draft.trimmable=false;
    plan.draft.depth=2;
    Port one;
    const auto slow=run(one,plan);
    CHECK(!slow.enabled && !slow.draft.proposed && slow.forward_calls==7);
    plan.draft.depth=3;
    Port two;
    const auto fast=run(two,plan);
    CHECK(fast.enabled && fast.draft.proposed>0 && fast.forward_calls<7);
    CHECK(one.output==two.output && one.ids==two.ids);
    plan.draft.depth=0;plan.draft.trimmable=true;
    CHECK(plan.admit(1));
}
void sources() {
    for (auto source:{Source::raw,Source::stock,Source::graph}) {
        for (std::size_t n:{1U,7U}) {
            auto plan=standard(n,0);plan.source=source;
            Port p;
            const auto stats=run(p,plan);
            CHECK(stats.forward_calls==n-1 && !stats.stopped && !stats.enabled);
            CHECK(p.output==Sequence(n,1) && p.ids.size()==2+n);
            CHECK(p.direct==(source==Source::raw?static_cast<int>(n):0));
            CHECK(p.stock_count==(source==Source::stock?static_cast<int>(n):0));
            CHECK(p.graphs==(source==Source::graph?static_cast<int>(n):0));
            CHECK(p.checks==2*static_cast<int>(n) && p.reset_count==1 && p.traces==1);
        }
        auto plan=standard();plan.source=source;
        Port port({1,1},{eos});
        const auto report=run(port,plan);
        CHECK(port.output.empty() && port.steps.empty() && report.stopped && !report.rows);
    }
}
void full() {
    Port repeat;
    const auto one=run(repeat,standard(33,31));
    CHECK(one.rows==32 && one.forward_calls==1 && one.draft.batches==1);
    CHECK(one.draft.accepted==31 && !one.draft.discarded && !repeat.trimmed);
    CHECK(repeat.ids.size()==35 && repeat.output==Sequence(33,1));
    CHECK(repeat.source_rows.size()==33 && repeat.source_rows[1]==-32 && repeat.source_rows.back()==-1);
    Port stop({1,1,eos,2,1},{1,4,4});
    const auto stopped=run(stop,standard(3,1));
    CHECK(stop.steps.front()==1 && !stopped.draft.proposed && !stopped.stopped);
    CHECK(stop.output==Sequence({1,4,4}));
}
void partial() {
    Port p({1,1,2,4,1},{1,2,eos});
    const auto report=run(p);
    CHECK(report.stopped && report.draft.accepted==1 && report.draft.discarded==2);
    CHECK(p.trimmed==1 && !p.cleared && !report.replayed);
    CHECK(p.output==Sequence({1,2}) && p.ids==Sequence({1,1,2,4,1,1,2}));
    CHECK(p.source_rows==std::vector<int>({-1,-4,-3}));
    Port q({1,1,2,4,1},{1,3,1,1,1,1,1,1});
    const auto next=run(q);
    CHECK(q.steps.size()>=3 && q.steps[0]==4 && q.steps[1]==1 && q.steps[2]==1);
    CHECK(q.output==q.script && next.draft.discarded>=3 && q.trimmed>=1);
}
Port replay_port() {
    Sequence ids(43,5);
    ids.insert(ids.end(),{1,1,2,4,1});
    return Port(std::move(ids),{1,2,eos},Trim::denied);
}
void replay() {
    auto cfg=standard();
    cfg.geometry.batch=cfg.geometry.micro=4;
    for (auto kind:{Trim::denied,Trim::bad_pos}) {
        auto p=replay_port();
        p.trim_result=kind;
        auto expected=p.ids;
        expected.insert(expected.end(),{1,2});
        const auto report=run(p,cfg);
        CHECK(report.stopped && report.replayed==50 && p.trimmed==1 && p.cleared==1);
        CHECK(p.replay_size.size()==13 && p.replay_size.back()==2 &&
              std::count(p.replay_size.begin(),p.replay_size.end(),4)==12);
        CHECK(p.ids==expected && p.output==Sequence({1,2}));
        CHECK(report.rows==4 && report.forward_calls==1);
    }
}
void damaged() {
    for (auto mode:{Failure::skip,Failure::extra,Failure::wrong,Failure::replay,Failure::reset}) {
        auto p=replay_port();p.fail=mode;
        fails(mode==Failure::reset?"invalid_decode_reset":"invalid_decode_commit",[&]{(void)run(p);});
        CHECK(p.output==Sequence({1}));
    }
}
void errors() {
    for (auto at:{1,2,3,4,5,6,7}) {
        Port p;
        p.stop_at=at;
        fails("cancelled",[&]{(void)run(p);});
        CHECK(p.checks==at && p.output.size()==(at<=2 ? 0U:1U));
    }
    for (auto failure:{Failure::process,Failure::publish,Failure::abort_trim}) {
        auto p=replay_port();
        p.fail=failure;
        const auto reason=failure==Failure::process?"capacity":
            failure==Failure::publish?"sink_failed":"trim_cancelled";
        fails(reason,[&]{(void)run(p);});
        CHECK(p.output==Sequence({1}));
    }
    auto p=replay_port();p.fail=Failure::clear;
    try {(void)run(p);CHECK(false);} catch(const std::bad_alloc&) {
        CHECK(p.output==Sequence({1}) && p.replay_size.empty());
    }
}

struct InvalidCount:Recent {
    static Candidate propose(Ids,Id token,std::size_t,std::size_t) noexcept {
        Candidate packet;
        packet.count=max;
        packet.ids[0]=token;
        return packet;
    }
};
struct InvalidId:Recent {
    static Candidate propose(Ids,Id token,std::size_t,std::size_t) noexcept {
        Candidate packet;
        packet.count=2;
        packet.ids[0]=token;
        packet.ids[1]=-1;
        return packet;
    }
};
void invalid_row() {
    for (auto mode:{Failure::missing,Failure::short_row}) {
        Port p;p.fail=mode;
        fails("missing_logits",[&]{(void)run(p);});CHECK(p.output.empty());
    }
    for (auto source:{Source::graph,Source::stock}) {
        auto cfg=standard();cfg.source=source;
        for (auto bad:{-1,8,400}) {
            Port p({1,1},{bad});
            fails("invalid_greedy_id",[&]{(void)run(p,cfg);});CHECK(p.output.empty());
            Port q({1,1},{1,1,bad});
            fails("invalid_greedy_id",[&]{(void)run(q,cfg);});CHECK(q.output==Sequence({1}));
        }
    }
    Port a,b;
    fails("invalid_draft",[&]{(void)run<DecoderV1<InvalidCount>>(a);});
    fails("invalid_greedy_id",[&]{(void)run<DecoderV1<InvalidId>>(b);});
    CHECK(a.steps.empty() && b.steps.empty());
}
void snapshots() {
    auto cfg=standard(8,0);
    cfg.draft.snapshots=true;
    Port p;
    const auto first=run(p,cfg);
    CHECK(first.forward_calls==7 && p.snapshot_count==7 && p.traces==1 && p.reset_count==1);
    p.output.clear();
    p.base=p.ids.size();
    p.row_start=0;p.rows=1;
    const auto replayed=run(p);
    CHECK(replayed.enabled && replayed.draft.accepted && p.snapshot_count==7);
    CHECK(p.traces==2 && p.reset_count==2 && p.output.size()==8);
}
void sweep() {
    unsigned seed=17;
    auto random=[&](){seed=seed*1664525U+1013904223U;return seed;};
    for (unsigned i=0;i<800;++i) {
        const auto n=1U+random()%64U;
        Sequence prefix(1U+random()%35U),reference(n);
        for (auto& id:prefix) id=static_cast<Id>((random()>>9U)%3U);
        for (auto& id:reference) id=static_cast<Id>((random()>>11U)%3U);
        if (i%2==0) reference[(random()>>8U)%n]=eos;
        const auto sep=std::find(reference.begin(),reference.end(),eos);
        const bool stop=sep!=reference.end();
        const Sequence wanted(reference.begin(),sep);
        Sequence expected=prefix;
        expected.insert(expected.end(),wanted.begin(),wanted.end());
        if (!stop) expected.pop_back();
        for (std::size_t window:{0U,1U,3U,15U,31U}) {
            auto cfg=standard(n,window);
            cfg.source=static_cast<Source>(i%3);
            Port p(prefix,reference);
            p.trim_result=static_cast<Trim>((i/3)%3);
            const auto stats=i%4<2?run<A>(p,cfg):run<B>(p,cfg);
            CHECK(p.output==wanted && p.ids==expected && stats.stopped==stop);
            CHECK(stats.rows==stats.forward_calls+stats.draft.proposed);
            CHECK(stats.draft.proposed==stats.draft.accepted+stats.draft.discarded);
            CHECK(stats.forward_calls+stats.draft.accepted==wanted.size()-(stop?0U:1U));
            CHECK((stats.replayed>0)==(p.cleared!=0));
        }
    }
}
void swap() {
    auto failed=replay_port();failed.fail=Failure::abort_trim;
    fails("trim_cancelled",[&]{(void)run<A>(failed);});
    for (std::size_t i=0;i<=31;++i) {
        auto a=replay_port(),b=replay_port();
        const auto first=run<A>(a,standard(40,i));
        const auto second=run<B>(b,standard(40,i));
        CHECK(first.rows==second.rows && first.replayed==second.replayed);
        CHECK(first.draft.discarded==second.draft.discarded && first.draft.accepted==second.draft.accepted);
        CHECK(a.output==b.output && a.output==Sequence({1,2}) && a.ids==b.ids);
        CHECK(a.source_rows==b.source_rows && a.steps==b.steps && a.replay_size==b.replay_size);
    }
}
void threaded() {
    std::array<unsigned,8> tally{};
    std::barrier start(8);
    {
        std::vector<std::jthread> threads;
        for (std::size_t i=0;i<tally.size();++i) {
            threads.emplace_back([&,i]{
                start.arrive_and_wait();
                for (unsigned j=0;j<100;++j) {
                    auto p=replay_port();
                    const auto report=i%2==0 ? run<A>(p):run<B>(p);
                    if (report.stopped && report.draft.accepted==1 && report.replayed==50 &&
                        p.output==Sequence({1,2})) ++tally[i];
                }
            });
        }
    }
    for (const auto count:tally) CHECK(count==100);
}
void group(int id) {
    constexpr std::array groups{
        contracts,dimensions,exceptional,boundaries,priorities,exhaustive,counters,invalid,
        permission,sources,full,partial,replay,damaged,errors,invalid_row,snapshots,sweep,swap,threaded
    };
    groups.at(static_cast<std::size_t>(id-1))();
}
} // namespace
int main(int argc,char** argv) {return test::run(argc,argv,20,group);}

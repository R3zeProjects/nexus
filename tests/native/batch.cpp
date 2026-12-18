#include "nexus_next/batch.hpp"
#include "assertions.hpp"
#include <barrier>
#include <map>
#include <new>
#include <set>
#include <stdexcept>
#include <thread>

namespace {
using namespace nexus::next::v1::batch;
using Sequence=std::vector<Id>;
constexpr Id highest=std::numeric_limits<Id>::max();
constexpr auto huge=std::numeric_limits<std::size_t>::max();

struct Set {
    std::set<Id> values;
    static inline thread_local int remaining=-1;
    [[nodiscard]] std::size_t size() const noexcept {return values.size();}
    auto begin() const noexcept {return values.begin();}
    void swap(Set& other) noexcept {values.swap(other.values);}
    void insert(Id id) {
        if (remaining==0) throw std::bad_alloc();
        if (remaining>0) --remaining;
        values.insert(id);
    }
    bool operator==(const Set&)const=default;
};
struct Fake {
    struct token {
        Id id=-1;
        std::array<Id,4> pos{};
        Set seq_ids;
        bool output=false,has_embd=false,has_state=false;
        std::size_t state_off{},embd_off{};
        Id state_row=-1,embd_row=-1,span{},attn_scope{};
        bool operator==(const token&)const=default;
    };
    std::size_t n_tokens_max=256,n_embd{};
    Id n_vocab=32,n_seq_max=2;
    std::vector<token> tokens;
    std::vector<float> state,embd;
    std::map<int,int> span_types;
    bool operator==(const Fake&)const=default;
};

enum class Defect {none,cancel,fault,barrier};
template<ValidatorV1 Rule>
struct Device:ComputeV1 {
    Fake target;
    int code{};
    bool dense=false,expert=false;
    bool stale=true,fail_dense=false,fail_expert=false;
    Defect defect=Defect::none;
    std::array<char,10> log{};
    std::size_t length{};
    unsigned invocations{};
    void note(char c) noexcept {if (length<log.size()) log[length++]=c;}
    std::string_view trace() const {return {log.data(),length};}
    bool prepared(const Request& frame) const noexcept override {return matches<Rule>(target,frame);}
    void clear_errors() noexcept override {
        stale=dense=expert=false;
        length=0;note('c');
    }
    int process() override {
        ++invocations;
        note('p');
        if (defect==Defect::fault) throw std::runtime_error("device");
        dense=fail_dense;expert=fail_expert;
        return code;
    }
    std::string dense_error() const override {return dense?"dense_view_error":"";}
    std::string expert_error() const override {return expert?"expert_view_error":"";}
    void sync() override {
        note('s');
        if (defect==Defect::barrier) throw std::runtime_error("sync");
    }
    void control() override {
        note('t');
        if (defect==Defect::cancel) throw std::runtime_error("cancelled");
    }
};
struct Alternate final:Device<Grouped> {
    int process() override {
        if (!prepared_for_execution()) throw std::logic_error("stale_device");
        note('p');
        ++invocations;
        return 0;
    }
    bool prepared_for_execution() const noexcept {return !stale && !target.tokens.empty();}
};
template<class Fn> void fails(std::string_view reason,Fn fn) {
    try {fn();} catch (const std::exception& e){CHECK(std::string_view(e.what())==reason);return;}
    CHECK(false);
}
constexpr Limits limits{128,16,true};
constexpr std::array<Id,4> data{15,4,0,31};
void contracts() {
    struct Old:Sequential {static constexpr int revision(){return 0;}};
    static_assert(StorageV1<Fake> && !StorageV1<int>);
    static_assert(ValidatorV1<Sequential> && ValidatorV1<Grouped> && !ValidatorV1<int>);
    static_assert(std::is_abstract_v<ComputeV1> && !std::is_copy_constructible_v<Device<Grouped>>);
    CHECK(ComputeV1::version==1 && Old::revision()==0);
    Fake store;
    CHECK(fill<Sequential>(store,{data,0,static_cast<Outputs>(42)})==-1 && store.tokens.empty());
    CHECK(fill<Grouped>(store,{data,0,static_cast<Outputs>(42)})==-1 && store.tokens.empty());
}
template<ValidatorV1 Rule> void invalid_inputs() {
    Fake holder;
    const auto attempt=[&](Ids ids) {
        const auto before=holder;
        CHECK(fill<Rule>(holder,{ids,0,Outputs::all})==-1 && before==holder);
    };
    CHECK(fill<Rule>(holder,{data,0,Outputs::last})==0);
    attempt({});
    holder.n_tokens_max=3;attempt(data);
    holder.n_tokens_max=4;holder.n_seq_max=0;attempt(data);
    holder.n_seq_max=1;holder.n_vocab=-1;attempt(data);
    holder.n_vocab=0;attempt(data);
    holder.n_vocab=32;
    attempt(Sequence{1,-1,2});
    attempt(Sequence{0,31,32});
    const auto before=holder;
    CHECK(pack<Rule,Fake>(nullptr,data.data(),4,0,true)<0);
    CHECK(pack<Rule>(&holder,nullptr,4,0,true)<0);
    CHECK(pack<Rule>(&holder,data.data(),5,0,true)<0);
    CHECK(pack<Rule>(&holder,data.data(),0,0,true)<0);
    CHECK(pack<Rule>(&holder,data.data(),-1,0,true)<0);
    CHECK(pack<Rule>(&holder,data.data(),4,-1,true)<0 && holder==before);
    CHECK(pack<Rule>(&holder,data.data(),4,0,false)==4);
}
void invalid() {invalid_inputs<Sequential>();invalid_inputs<Grouped>();}
void arithmetic() {
    Fake holder;
    CHECK(pack<Grouped>(&holder,data.data(),1,highest,true)==0);
    CHECK(holder.tokens[0].pos[0]==highest);
    CHECK(pack<Sequential>(&holder,data.data(),4,highest-3,true)==1);
    CHECK(holder.tokens.back().pos[0]==highest);
    const auto saved=holder;
    CHECK(pack<Sequential>(&holder,data.data(),4,highest-2,false)==-1 && saved==holder);
    CHECK(fill<Grouped>(holder,{data,huge,Outputs::all})==-1 && saved==holder);
    CHECK(fill<Sequential>(holder,{data,static_cast<std::size_t>(highest)+1,Outputs::all})==-1);
    CHECK(!geometry({data,huge,Outputs::none},{huge,highest,1}));
}
void outputs() {
    Fake holder;
    for (std::size_t n:{1U,2U,7U,64U,65U,256U}) {
        Sequence ids(n,7);
        for (auto mask:{Outputs::none,Outputs::last,Outputs::all}) {
            Request req{ids,129,mask};
            CHECK(fill<Grouped>(holder,req)>=0 && matches<Sequential>(holder,req));
            for (std::size_t i=0;i<n;++i) {
                const auto& row=holder.tokens[i];
                CHECK(row.id==7 && row.pos==std::array<Id,4>{static_cast<Id>(129+i),0,0,0});
                CHECK(row.output==(mask==Outputs::all || (mask==Outputs::last && i==n-1)));
                CHECK(row.seq_ids.values==std::set<Id>{0});
            }
        }
    }
}
void dirty() {
    Fake store;
    CHECK(fill<Sequential>(store,{data,0,Outputs::all})==0);
    store.n_embd=12;
    store.state={1,2};store.embd={0,1};store.span_types[0]=1;
    store.tokens[0].seq_ids.insert(1);
    store.tokens[1].seq_ids.values={1};
    store.tokens[2].seq_ids.values={};
    for (auto& row:store.tokens) {
        row.has_embd=row.has_state=true;
        row.embd_off=4;row.state_off=9;
        row.state_row=1;row.embd_row=2;row.attn_scope=4;row.span=6;
        row.pos={9,1,2,3};
    }
    Request req{data,41,Outputs::none};
    CHECK(fill<Grouped>(store,req)==1);
    CHECK(matches<Sequential>(store,req) && store.span_types.empty() && store.n_embd==0);
    Fake fresh;CHECK(fill<Sequential>(fresh,req)==0 && fresh==store);
}
void hot() {
    Sequence ids(256,2);
    Fake store;
    std::size_t prior=0;
    for (std::size_t n:{64U,64U,1U,7U,3U,64U,255U,256U,16U,16U}) {
        const auto* node=prior ? &*store.tokens[0].seq_ids.begin():nullptr;
        const auto nsets=fill<Sequential>(store,{Ids{ids}.first(n),13,Outputs::last});
        CHECK(nsets==static_cast<Id>(std::min(n,prior)));
        if (prior) CHECK(node==&*store.tokens[0].seq_ids.begin());
        prior=n;
    }
    const auto* rows=store.tokens.data();
    Set::remaining=0;
    for (std::size_t first=100;first<1000;++first) {
        const auto nsets=fill<Grouped>(store,{Ids{ids}.first(16),first,Outputs::all});
        CHECK(nsets==16 && rows==store.tokens.data());
    }
    Set::remaining=-1;
}
void injected() {
    Fake store;
    CHECK(fill<Grouped>(store,{data,0,Outputs::last})==0);
    store.tokens[1].seq_ids.insert(1);
    store.state={9,0};
    const auto old=store;
    const auto* node=&*store.tokens[0].seq_ids.begin();
    Sequence grow(10,8);
    for (int fail_after=0;fail_after<=6;++fail_after) {
        Set::remaining=fail_after;
        try {(void)fill<Sequential>(store,{grow,9,Outputs::all});CHECK(false);}
        catch (const std::bad_alloc&) {
            CHECK(store==old && node==&*store.tokens[0].seq_ids.begin());
        }
        Set::remaining=fail_after;
        CHECK(pack<Grouped>(&store,grow.data(),10,9,true)==-1 && store==old);
    }
    Set::remaining=-1;
    CHECK(fill<Grouped>(store,{grow,9,Outputs::all})==3 && store.tokens.size()==10);
}
void coverage() {
    Fake first,second;
    first.n_vocab=second.n_vocab=highest;
    for (std::size_t n=1;n<=128;++n) {
        Sequence ids(n,highest-1);
        for (std::size_t i=0;i<n;i+=3) ids[i]=static_cast<Id>(i);
        const Request req{ids,n,Outputs::last};
        CHECK(fill<Sequential>(first,req)==fill<Grouped>(second,req));
        CHECK(first==second && matches<Grouped>(second,req));
        for (std::size_t i=0;i<n;++i) {
            const auto temp=ids[i];
            ids[i]=(i%2)?highest:-1;
            CHECK(fill<Sequential>(first,req)==-1 && fill<Grouped>(second,req)==-1);
            CHECK(first==second && !matches<Sequential>(second,req));
            ids[i]=temp;
        }
    }
}
void orders() {
    Device<Sequential> p;
    Sequence active(10,7);
    const auto old=active;
    const auto reject=[&](Request req,Limits lim,std::string_view why) {
        fails(why,[&]{submit(p,req,lim,active);});
        CHECK(active==old && p.invocations==0 && p.stale);
    };
    reject({data,8},limits,"input_order");
    reject({data,10},{12,8,false},"context_exceeded");
    reject({data,10},{128,3,false},"invalid_batch_geometry");
    reject({data,10},{128,129,false},"invalid_batch_geometry");
    reject({data,10},{huge,8,false},"invalid_batch_geometry");
    reject({data,10},{65538,65537,false},"invalid_batch_geometry");
    reject({Ids{active}.subspan(1,2),10},limits,"batch_alias");
    reject({{},10},limits,"invalid_batch_geometry");
    reject({data,10},limits,"batch_rejected");
}
void mismatch() {
    Device<Grouped> p;
    Sequence active;
    const Request req{data,0,Outputs::last};
    auto damaged=[&](auto fn) {
        CHECK(fill<Sequential>(p.target,req)>=0);
        fn(p.target);
        fails("batch_rejected",[&]{submit(p,req,limits,active);});
        CHECK(p.invocations==0 && active.empty() && p.stale);
    };
    damaged([](auto& t){t.tokens[0].id=0;});
    damaged([](auto& t){t.tokens[0].seq_ids.insert(1);});
    damaged([](auto& t){t.tokens[2].pos[0]=0;});
    damaged([](auto& t){t.tokens[1].pos[3]=1;});
    damaged([](auto& t){t.tokens[1].output=true;});
    damaged([](auto& t){t.tokens[3].output=false;});
    damaged([](auto& t){t.tokens[1].has_embd=true;});
    damaged([](auto& t){t.tokens[1].has_state=true;});
    damaged([](auto& t){t.tokens[1].embd_row=0;});
    damaged([](auto& t){t.tokens[1].state_row=0;});
    damaged([](auto& t){t.tokens[1].embd_off=2;});
    damaged([](auto& t){t.tokens[1].state_off=3;});
    damaged([](auto& t){t.tokens[1].span=3;});
    damaged([](auto& t){t.tokens[3].attn_scope=4;});
    damaged([](auto& t){t.embd={0};});
    damaged([](auto& t){t.state={0};});
    damaged([](auto& t){t.n_embd=1;});
    damaged([](auto& t){t.span_types[0]=6;});
    damaged([](auto& t){t.tokens.pop_back();});
}
void success() {
    for (bool sync:{false,true}) {
        Device<Sequential> p;
        Sequence active,expected;
        for (std::size_t n:{4U,4U,4U,1U}) {
            const Request f{Ids{data}.first(n),active.size(),Outputs::last};
            CHECK(fill<Grouped>(p.target,f)>=0);
            submit(p,f,{13,4,sync},active);
            expected.insert(expected.end(),f.ids.begin(),f.ids.end());
            CHECK(active==expected && p.trace()==(sync?"cpst":"cpt"));
        }
        CHECK(p.invocations==4 && active.size()==13 && !p.stale);
    }
}
void priority() {
    const Request req{data,0,Outputs::all};
    for (const int code:{1,2,-1,-3,std::numeric_limits<int>::min()}) {
        for (int mask=0;mask<=3;++mask) {
            Device<Sequential> p;
            Sequence active;
            CHECK(fill<Grouped>(p.target,req)==0);
            p.code=code;p.fail_dense=(mask&1)!=0;p.fail_expert=(mask&2)!=0;
            const auto reason=p.fail_dense?"dense_view_error":p.fail_expert?"expert_view_error":
                code==1?std::string{"kv_capacity"}:"decode_failed:"+std::to_string(code);
            fails(reason,[&]{submit(p,req,limits,active);});
            CHECK(active.empty() && p.invocations==1 && p.trace()==(mask?"cp":"cpt"));
        }
    }
}
void exceptional() {
    const Request req{data,2,Outputs::last};
    for (auto issue:{Defect::cancel,Defect::fault,Defect::barrier}) {
        for (int code:{0,1,-1}) {
            Device<Grouped> p;
            p.defect=issue;p.code=code;
            Sequence active{1,2};
            CHECK(fill<Sequential>(p.target,req)==0);
            const auto reason=issue==Defect::fault?"device":issue==Defect::cancel?"cancelled":
                code==1?"kv_capacity":code==-1?"decode_failed:-1":"sync";
            fails(reason,[&]{submit(p,req,limits,active);});
            CHECK(active==Sequence({1,2}) && p.invocations==1);
        }
    }
    Device<Sequential> p;
    p.defect=Defect::cancel;p.code=1;p.fail_dense=true;
    Sequence active{1,2};
    CHECK(fill<Sequential>(p.target,req)==0);
    fails("dense_view_error",[&]{submit(p,req,limits,active);});
    CHECK(active==Sequence({1,2}) && p.trace()=="cp");
}
void recovery() {
    Device<Sequential> p;
    p.code=1;p.fail_expert=true;
    Sequence active;
    Request f{data,0,Outputs::all};
    CHECK(fill<Sequential>(p.target,f)==0);
    fails("expert_view_error",[&]{submit(p,f,limits,active);});
    CHECK(p.expert && active.empty());
    // Simulated device reset; a stale fault must be cleared again at the actual submit.
    p.fail_expert=false;p.code=0;f.outputs=Outputs::last;
    CHECK(fill<Sequential>(p.target,f)==4);
    submit(p,f,limits,active);
    CHECK(active==Sequence(data.begin(),data.end()) && !p.expert && p.invocations==2);
}
void growth() {
    Device<Sequential> p;
    Sequence active;
    unsigned changes=0;
    for (std::size_t i=0;i<4096;++i) {
        const auto cap=active.capacity();
        Request frame{Ids{data}.first(1),i,Outputs::last};
        CHECK(fill<Grouped>(p.target,frame)>=0);
        submit(p,frame,{4096,1,false},active);
        if (active.capacity()!=cap) ++changes;
        CHECK(active.size()==i+1 && active.back()==15 && active.capacity()<=4096);
    }
    CHECK(changes<=13 && p.invocations==4096);
    fails("context_exceeded",[&]{submit(p,{Ids{data}.first(1),4096},{4096,1,false},active);});
    CHECK(p.invocations==4096 && active.size()==4096);
}
template<ValidatorV1 Rule,class DeviceType>
Sequence route(DeviceType& p,std::size_t width,bool assertions) {
    Sequence ids;
    for (std::size_t i=0;i<117;++i) ids.push_back(static_cast<Id>(i%31));
    Sequence active;
    for (std::size_t start=0;start<ids.size();) {
        const auto n=std::min(width,ids.size()-start);
        Request frame{Ids{ids}.subspan(start,n),start,start+n==ids.size()?Outputs::last:Outputs::none};
        if (fill<Rule>(p.target,frame)<0) throw std::logic_error("unexpected denial");
        submit(p,frame,{128,width,true},active);
        if (assertions) CHECK(p.trace()=="cpst" && active.size()==start+n);
        start+=n;
    }
    return active;
}
void swap() {
    for (std::size_t n=1;n<=64;++n) {
        Device<Sequential> p;
        Alternate q;
        auto a=route<Grouped>(p,n,true);
        auto b=route<Sequential>(q,n,true);
        CHECK(a==b && p.target==q.target && p.invocations==q.invocations && a.size()==117);
    }
}
void mix() {
    Device<Grouped> p;
    Sequence active;
    for (const auto& pair:{std::pair{9U,Outputs::none},std::pair{5U,Outputs::last},
                          std::pair{4U,Outputs::all},std::pair{1U,Outputs::all},
                          std::pair{8U,Outputs::last}}) {
        Sequence block(pair.first,static_cast<Id>(pair.first));
        const Request frame{block,active.size(),pair.second};
        CHECK(fill<Sequential>(p.target,frame)>=0);
        submit(p,frame,limits,active);
        for (std::size_t i=0;i<block.size();++i)
            CHECK(p.target.tokens[i].pos[0]==static_cast<Id>(frame.first+i) && active[frame.first+i]==block[i]);
    }
    CHECK(p.invocations==5 && active.size()==27);
    fails("invalid_batch_geometry",[&]{submit(p,{{},27,Outputs::none},limits,active);});
    CHECK(p.invocations==5);
}
void concurrency() {
    std::array<unsigned,8> counts{};
    std::barrier begin(8);
    {
        std::vector<std::jthread> workers;
        for (std::size_t i=0;i<counts.size();++i) {
            workers.emplace_back([&,i]{
                begin.arrive_and_wait();
                for (std::size_t n=1;n<=64;++n) {
                    Device<Sequential> a;
                    Alternate b;
                    const auto ids=i%2==0?route<Sequential>(a,n,false):route<Grouped>(b,n,false);
                    if (ids.size()==117 && ids.back()==23) ++counts[i];
                }
            });
        }
    }
    for (auto count:counts) CHECK(count==64);
}
void group(int id) {
    constexpr std::array groups{contracts,invalid,arithmetic,outputs,dirty,hot,injected,coverage,orders,mismatch,
                                success,priority,exceptional,recovery,growth,swap,mix,concurrency};
    groups.at(static_cast<std::size_t>(id-1))();
}
} // namespace
int main(int argc,char** argv) {return test::run(argc,argv,18,group);}

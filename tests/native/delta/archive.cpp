#include "../../src/delta.hpp"
#include "../assertions.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

namespace {
using namespace titan::decoder::v1;
namespace kv=titan::decoder::v1::detail;
using Book=kv::Delta;
using Tokens=std::vector<Token>;
constexpr Count index=sizeof(Book),page=Book::page_bytes();
constexpr Count budget=Count{8}<<20,max=std::numeric_limits<Count>::max(),row=3*sizeof(float);
static_assert(Book::version==1 && kv::ArchivePolicy::version==1 &&
              !std::is_copy_constructible_v<Book> && !std::is_move_constructible_v<Book>);
template<class Op>
void reject(Op op,Error code) {
    try { op(); }
    catch (const Failure& f) { CHECK(f.code==code);return; }
    CHECK(false);
}
void start(kv::Prefix& p,Prompt ids,Count values=3) {
    p.discard();
    CHECK(p.start(ids,{max_context,values,16},budget)==0);
}
void fill(kv::Prefix& p,Prompt ids,Count size) {
    while (p.size()<size) {
        const Count i=p.size();
        p.append(i,ids[i]);
        auto r=p.row(i);
        for (Count j=0;j<r.size();++j) r[j]=j ? float(ids[i]*17U)+float(j) : -0.0F;
    }
}
void equal(const kv::Prefix& p,Prompt ids,Count size) {
    CHECK(p.size()==size && std::ranges::equal(p.ids(),ids.first(size)));
    for (Count i=0;i<size;++i) {
        const auto values=p.row(i);
        CHECK(std::bit_cast<Token>(values[0])==0x80000000U);
        for (Count j=1;j<values.size();++j) CHECK(values[j]==float(ids[i]*17U)+float(j));
    }
}
Count allocations=0,fail_on=0;
float* captured{};
std::unique_ptr<float[]> count(Count n) {
    if (++allocations==fail_on) throw std::bad_alloc{};
    auto data=kv::allocate_row(n);
    captured=data.get();
    return data;
}
std::unique_ptr<float[]> fail(Count) {return {};}
Count invalid(kv::Lengths) noexcept {return 0;}
void limits() {
    for (auto config:std::array<Checkpoints,7>{{
        {0},{max_budget+1},{budget,0},{budget,65},{budget,1,0},{budget,2,262145},{max,max,max}}})
        reject([&]{Book b(config);},Error::invalid_limits);
    reject([]{Book b({index-1});},Error::budget_exhausted);
    reject([]{Book b({budget},{nullptr});},Error::invalid_limits);
    reject([]{Book b({budget},{kv::scan_leaf,nullptr});},Error::invalid_limits);
    CHECK(!Book::price(0,1,max_budget) && !Book::price(1,0,max_budget));
    CHECK(!Book::price(max,1,max_budget) && !Book::price(1,max,max_budget));
    CHECK(!Book::price(1,1,max) && !Book::price(max_context+1,1,max_budget));
    CHECK(Book::price(1,(max_budget-page)/4,max_budget)==max_budget);
    Book empty({index});
    kv::Prefix p;
    Tokens all(max_context,8);
    start(p,all);fill(p,all,1);
    CHECK(!empty.capture(p,{}) && empty.audit({})==Verification{});
    for (Count n:std::array<Count,5>{1,63,64,65,max_context}) {
        const Count exact=((n+63)/64)*page+n*row;
        CHECK(Book::price(n,3,budget)==exact);
        CHECK(Book::price(n,3,exact)==exact);
        CHECK(Book::price(n,3,exact-1)==0);
        Book full({index+exact,64,262144});
        Book shy({index+exact-1});
        if (n>1) {start(p,all);fill(p,all,1);CHECK(shy.capture(p,{}));}
        auto before=shy.audit({});
        fill(p,all,n);
        CHECK(!shy.capture(p,{}) && shy.audit({})==before);
        CHECK(full.capture(p,{}) && full.retained()==CheckpointState{});
        CHECK(!full.capture(p,{}));
        full.publish();
        auto s=full.retained();
        CHECK(s.bytes==exact && s.count==1 && s.latest==n);
        const auto a=full.audit({});
        CHECK(a.verified==1 && a.verified_bytes==n*(row+4) && a.latest_bytes==a.verified_bytes &&
              !a.increment_bytes);
        full.clear();full.clear();
        CHECK(full.retained()==CheckpointState{} && full.audit({})==Verification{});
    }
}
void copies() {
    allocations=0;
    Book b({budget,4},{kv::oldest_leaf,count});
    Tokens ids{9,2,3,4,5,6,7,8};
    kv::Prefix p;
    start(p,ids);
    for (Count n:std::array<Count,3>{2,4,6}) {
        fill(p,ids,n);
        CHECK(b.capture(p,{}) && allocations==n);
    }
    b.publish();
    auto state=b.retained();
    auto check=b.audit({});
    CHECK(check.verified==3 && check.verified_bytes==12*(row+4) && check.latest_bytes==6*(row+4));
    CHECK(check.increment_bytes==2*(row+4)+Book::cut_bytes() && allocations==6);
    p.row(1)[1]=0.0F;
    p.discard();
    for (Count limit:std::array<Count,6>{1,2,3,4,6,8}) {
        auto prompt=Prompt{ids}.first(limit);
        start(p,prompt);
        const auto n=((limit-1)/2)*2;
        CHECK(b.restore(prompt,p,{})==bool(n));
        equal(p,prompt,n);
        if (n) p.row(0)[0]=1.0F;
        CHECK(check==b.audit({}) && state==b.retained() && allocations==6);
    }
    auto miss=ids;miss[1]=7;
    start(p,miss);CHECK(!b.restore(miss,p,{}));CHECK(b.audit({})==check);
    auto branch=ids;branch[4]=8;
    start(p,branch);
    CHECK(b.restore(branch,p,{}));equal(p,branch,4);
    fill(p,branch,6);CHECK(b.capture(p,{}));CHECK(allocations==12);
    CHECK(b.audit({}).verified==1);
    p.row(0)[0]=0.0F;
    fill(p,branch,7);CHECK(b.capture(p,{}) && allocations==19);
    CHECK(b.audit({}).verified==1);
    start(p,branch);CHECK(b.restore(branch,p,{}));
    CHECK(p.size()==7 && std::bit_cast<Token>(p.row(0)[0])==0U);
    CHECK(allocations==19);
}
void model() {
    for (auto select:{kv::scan_leaf,kv::oldest_leaf}) {
        for (Count slots:std::array<Count,4>{1,2,3,64}) {
            Book b({budget,slots},{select});
            kv::Prefix p,out;
            std::vector<Tokens> prior;
            Tokens input(96,4);
            for (Count attempt=1;attempt<=320;++attempt) {
                Count length=attempt%89+1;
                if (attempt%97==0) input[8]+=1;
                if (attempt%137==0) input[0]+=1;
                Tokens next(input.begin(),input.begin()+static_cast<std::ptrdiff_t>(length));
                const auto prefix=[](const Tokens& a,const Tokens& x) {
                    return a.size()<=x.size() && std::equal(a.begin(),a.end(),x.begin());
                };
                const bool save=prior.empty() || !prefix(next,prior.back());
                if (save) {
                    if (!prior.empty() && !prefix(prior.back(),next)) prior.clear();
                    if (prior.size()==slots) prior.erase(prior.begin()+(slots>1 ? 1 : 0));
                    prior.push_back(next);
                }
                start(p,input);fill(p,input,length);
                CHECK(b.capture(p,{})==save);
                b.publish();
                Count total=0;
                for (const auto& item:prior) total+=item.size();
                const auto a=b.audit({});
                CHECK(a.verified==prior.size() && a.verified_bytes==total*(row+4));
                CHECK(a.latest_bytes==prior.back().size()*(row+4));
                CHECK(b.retained().bytes==Book::price(prior.back().size(),3,budget));
                CHECK(b.retained().count==prior.size());
                auto query=input;
                const auto fork=(attempt*17)%96;
                ++query[fork];
                Count keep=0;
                for (const auto& item:prior) if (prefix(item,query)) keep=item.size();
                start(out,query);CHECK(b.restore(query,out,{})==bool(keep));equal(out,query,keep);
                CHECK(b.audit({})==a);
            }
        }
    }
}
void failures() {
    Tokens input{1,2,3,4,5};
    kv::Prefix p;
    start(p,input);fill(p,input,2);
    Book b({budget},{kv::oldest_leaf,count});
    allocations=0;fail_on=3;
    CHECK(b.capture(p,{}));fill(p,input,3);CHECK(!b.capture(p,{}));
    CHECK(b.audit({})==Verification{});
    Book no({budget},{kv::oldest_leaf,fail});
    CHECK(!no.capture(p,{}) && no.audit({})==Verification{});
    Book bad({budget,2},{invalid});
    CHECK(bad.capture(p,{}));fill(p,input,4);CHECK(bad.capture(p,{}));fill(p,input,5);
    reject([&]{(void)bad.capture(p,{});},Error::internal_error);
    fail_on=0;start(p,input);fill(p,input,2);
    CHECK(b.capture(p,{}));b.publish();
    kv::Prefix short_width;start(short_width,input,1);
    reject([&]{(void)b.restore(input,short_width,{});},Error::internal_error);
    reject([&]{(void)b.restore(input,p,{});},Error::internal_error);
    kv::Prefix no_live({kv::linear,fail});start(no_live,input);
    reject([&]{(void)b.restore(input,no_live,{});},Error::allocation_failed);
    CHECK(!no_live.size());
    std::stop_source stop;CHECK(stop.request_stop());
    reject([&]{(void)b.audit(stop.get_token());},Error::cancelled);
    reject([&]{(void)b.restore(input,no_live,stop.get_token());},Error::cancelled);
    reject([&]{(void)b.capture(p,stop.get_token());},Error::cancelled);
    CHECK(b.audit({}).verified==1);
    // Inject via the test allocator, never via a production import or public handle.
    auto* first_cut=captured;
    fill(p,input,4);CHECK(b.capture(p,{}));
    first_cut[0]=0.0F;
    reject([&]{(void)b.audit({});},Error::internal_error);
    kv::Prefix fresh;start(fresh,input);
    reject([&]{(void)b.restore(input,fresh,{});},Error::internal_error);
    CHECK(!fresh.size());b.clear();b.clear();CHECK(b.audit({})==Verification{});
}
void run(int i) {
    switch (i) {case 1:limits();break;case 2:copies();break;case 3:model();break;case 4:failures();break;}
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,4,run); }

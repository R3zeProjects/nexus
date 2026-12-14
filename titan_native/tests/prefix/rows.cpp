#include "../../src/prefix.hpp"
#include "../assertions.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
using namespace titan::decoder::v1;
namespace kv=titan::decoder::v1::detail;
using Ids=std::vector<Token>;
constexpr Count limit=Count{1}<<20;
constexpr kv::Geometry small{8,12,64};
const Ids draft{1,7,4,42};
constexpr auto any=std::numeric_limits<Count>::max();
constexpr auto high=std::numeric_limits<Token>::max();
static_assert(!std::is_copy_constructible_v<kv::Prefix> && !std::is_move_constructible_v<kv::Prefix>);
static_assert(kv::Prefix::version==1 && kv::Policy::version==1);

template<typename Action>
void reject(Action action,Error code) {
    try { action(); }
    catch (const Failure& failure) { CHECK(failure.code==code);return; }
    CHECK(false);
}
Count correct(Prompt a,Prompt b) {
    Count i{};
    while (i<a.size() && i<b.size() && a[i]==b[i]) ++i;
    return i;
}
void check_match(Prompt a,Prompt b) {
    const auto n=correct(a,b);
    CHECK(kv::linear(a,b)==n);
    CHECK(kv::blocked(a,b)==n);
}
void matching() {
    std::vector<Ids> each{Ids{}};
    for (unsigned n=1;n<=7;++n) {
        for (unsigned mask=0;mask<(1u<<n);++mask) {
            Ids seq;
            for (unsigned bit=0;bit<n;++bit) seq.push_back(mask&(1u<<bit) ? high : 0);
            each.push_back(std::move(seq));
        }
    }
    for (const auto& a:each) for (const auto& b:each) check_match(a,b);
    Ids a(max_context,high),b=a;
    check_match(a,b);
    for (Count n=0;n<max_context;++n) {
        b[n]=0;
        check_match(a,b);
        check_match(Prompt{b}.first(n),a);
        b[n]=high;
    }
}
void fill(kv::Prefix& bank,Prompt ids) {
    for (Count i=bank.size();i<ids.size();++i) {
        bank.append(i,ids[i]);
        auto line=bank.row(i);
        for (Count j=0;j<line.size();++j) line[j]=float(i*100+j);
    }
    bank.publish();
}
void live() {
    for (auto matcher:{kv::linear,kv::blocked}) {
        kv::Prefix bank({matcher});
        CHECK(bank.size()==0 && bank.retained()==kv::Retention{});
        CHECK(bank.start(draft,small,limit)==0);
        fill(bank,draft);
        CHECK(bank.retained()==kv::Retention{4,192});
        const auto* first=bank.row(0).data();
        const auto* second=bank.row(1).data();
        CHECK(bank.start(draft,small,limit)==3);
        CHECK(bank.retained()==kv::Retention{} && bank.size()==3);
        CHECK(bank.row(0).data()==first && bank.row(1).data()==second);
        CHECK(bank.row(2)[11]==211.0F);
        fill(bank,draft);
        const Ids extended{1,7,4,42,0,high};
        CHECK(bank.start(extended,small,limit)==4);
        fill(bank,extended);
        CHECK(bank.retained()==kv::Retention{6,288});
        const Ids branch{1,7,42,42,0,high};
        CHECK(bank.start(branch,small,limit)==2 && bank.row(1).data()==second);
        fill(bank,branch);
        CHECK(bank.start(Ids{1,7},small,limit)==1 && bank.row(0).data()==first);
        fill(bank,Ids{1,7});
        CHECK(bank.start(Ids{1},small,limit)==0);
        fill(bank,Ids{1});
        CHECK(bank.start(Ids{3,7},small,limit)==0);
        bank.discard();
        CHECK(bank.start(draft,small,limit)==0);
        bank.discard();
    }
}
void budget() {
    kv::Prefix bank;
    constexpr Count exact=sizeof(bank)+8*12*sizeof(float)+64;
    CHECK(bank.start(draft,small,exact)==0);
    fill(bank,draft);
    reject([&]{(void)bank.start(draft,small,exact-1);},Error::budget_exhausted);
    CHECK(bank.size()==0 && bank.retained()==kv::Retention{});
    for (Count quota:{Count{0},max_budget+1,any})
        reject([&]{(void)bank.start(draft,small,quota);},Error::invalid_limits);
    for (Count quota:{Count{1},Count{sizeof(bank)},Count{sizeof(bank)+64}})
        reject([&]{(void)bank.start(draft,small,quota);},Error::budget_exhausted);
    for (auto g:{kv::Geometry{},kv::Geometry{0,12,64},kv::Geometry{3,12,64},kv::Geometry{8,0,64},
                 kv::Geometry{max_context+1,12,64},kv::Geometry{any,12,64}})
        reject([&]{(void)bank.start(draft,g,limit);},Error::invalid_request);
    for (auto g:{kv::Geometry{8,any,64},kv::Geometry{8,12,any},kv::Geometry{max_context,any/16,64}})
        reject([&]{(void)bank.start(draft,g,max_budget);},Error::budget_exhausted);
    reject([&]{(void)bank.start({},small,limit);},Error::invalid_request);
    const Ids full(max_context,high);
    CHECK(bank.start(full,{max_context,2,64},limit)==0);
    fill(bank,full);
    CHECK(bank.retained()==kv::Retention{4096,32768});
    CHECK(bank.start(full,{max_context,2,64},limit)==max_context-1);
    bank.append(max_context-1,high);
    reject([&]{bank.append(max_context,high);},Error::internal_error);
    bank.discard();
}
Count over(Prompt,Prompt) noexcept { return any; }
Count short_match(Prompt,Prompt) noexcept { return 0; }
Count lies(Prompt a,Prompt) noexcept { return a.empty()?0:1; }
std::unique_ptr<float[]> no_storage(Count) { return {}; }
std::unique_ptr<float[]> exhausted(Count) { throw std::bad_alloc{}; }
void failures() {
    for (auto matcher:{short_match,lies}) {
        kv::Prefix bank({matcher});
        CHECK(bank.start(draft,small,limit)==0);
        fill(bank,draft);
        reject([&]{(void)bank.start(matcher==lies ? Ids{3,4,42} : draft,small,limit);},Error::internal_error);
        CHECK(!bank.size() && bank.retained()==kv::Retention{});
    }
    kv::Prefix bad({over});
    reject([&]{(void)bad.start(draft,small,limit);},Error::internal_error);
    for (auto allocator:{no_storage,exhausted}) {
        kv::Prefix bank({kv::linear,allocator});
        CHECK(bank.start(draft,small,limit)==0);
        reject([&]{bank.append(0,7);},Error::allocation_failed);
        CHECK(bank.size()==0 && bank.retained()==kv::Retention{});
    }
    kv::Prefix bank;
    CHECK(bank.start(draft,small,limit)==0);
    reject([&]{bank.append(1,1);},Error::internal_error);
    bank.discard();
    bank.discard();
    CHECK(!bank.size() && bank.retained()==kv::Retention{});
}
void run(int n) {
    switch (n) {
    case 1: matching();break;
    case 2: live();break;
    case 3: budget();break;
    case 4: failures();break;
    default: CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,4,run); }

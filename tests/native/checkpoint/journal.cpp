#include "../../src/checkpoints.hpp"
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
using Tokens=std::vector<Token>;
constexpr Count limit=Count{1}<<20;
constexpr Count index=sizeof(kv::Journal);
constexpr Count max=std::numeric_limits<Count>::max();
constexpr Count cost=4+4*3;
static_assert(kv::Journal::version==1 && kv::ArchivePolicy::version==1 &&
              !std::is_copy_constructible_v<kv::Journal> && !std::is_move_constructible_v<kv::Journal>);

template<class Action>
void reject(Action act,Error error) {
    try { act(); }
    catch (const Failure& f) { CHECK(f.code==error);return; }
    CHECK(false);
}
float sample(Count i,Count j) {
    if (i==0 && j==0) return -0.0F;
    return float(i*10+j+1)/7.0F;
}
void start(kv::Prefix& live,Prompt ids,Count width=3) {
    live.discard();
    CHECK(live.start(ids,{max_context,width,1},limit)==0);
}
void append(kv::Prefix& live,Prompt ids,Count end) {
    while (live.size()<end) {
        const auto pos=live.size();
        live.append(pos,ids[pos]);
        auto data=live.row(pos);
        for (Count j=0;j<data.size();++j) data[j]=sample(pos,j);
    }
}
void budget() {
    for (const auto config:std::array<Checkpoints,7>{{
        {0},{max_budget+1},{limit,0},{limit,65},{limit,1,0},{limit,2,262145},{max,max,max}}})
        reject([&]{kv::Journal z(config);},Error::invalid_limits);
    reject([]{kv::Journal z({index-1});},Error::budget_exhausted);
    CHECK(kv::Journal::price(0,1,max_budget)==0);
    CHECK(kv::Journal::price(1,0,max_budget)==0);
    CHECK(kv::Journal::price(1,max,max_budget)==0);
    CHECK(kv::Journal::price(max,1,max_budget)==0);
    CHECK(kv::Journal::price(max,max,max)==0);
    CHECK(kv::Journal::price(1,max_budget/4-1,max_budget)==max_budget);
    CHECK(kv::Journal::price(max_context,3,limit)==max_context*cost);
    CHECK(kv::Journal::price(max_context+1,3,limit)==0);
    CHECK(kv::Journal::price(1,3,cost-1)==0);
    CHECK(kv::Journal::price(1,3,cost)==cost);
    kv::Prefix live;
    const Tokens ids{8,9};start(live,ids);append(live,ids,1);
    for (Count room:{Count{0},cost-1,cost,cost+1}) {
        kv::Journal z({index+room,64,262144});
        CHECK(z.capture(live,{})==(room>=cost));
        CHECK(!z.capture(live,{}));
        CHECK(z.retained()==CheckpointState{});
        z.publish();
        CHECK(z.retained().count==Count(room>=cost));
        CHECK(z.retained().bytes==(room>=cost ? cost : 0));
        z.clear();z.clear();CHECK(z.retained()==CheckpointState{});
    }
}
void restore() {
    kv::Prefix live,other;
    kv::Journal z({limit,4,2});
    const Tokens ids{1,2,3,4,5,6,7,8,9};
    start(live,ids);
    for (Count n:{2u,4u,6u,8u}) {
        append(live,ids,n);
        CHECK(z.capture(live,{}));
    }
    z.publish();
    CHECK(z.retained()==CheckpointState{20*cost,4,8});
    for (Count i=0;i<live.size();++i) std::ranges::fill(live.row(i),42.0F);
    const auto check=[&](Prompt q,Count n) {
        z.filter(q);start(other,q);
        CHECK(z.restore(q,other,{})==bool(n) && other.size()==n);
        CHECK(std::ranges::equal(other.ids(),q.first(n)));
        for (Count i=0;i<n;++i) {
            CHECK(other.row(i).data()!=live.row(i).data());
            for (Count j=0;j<3;++j)
                CHECK(std::bit_cast<unsigned>(other.row(i)[j])==std::bit_cast<unsigned>(sample(i,j)));
        }
        if (n) std::ranges::fill(other.row(0),-1.0F);
    };
    check(ids,8);check(ids,8);
    check(Prompt{ids}.first(8),6); // exact match must leave the final input ID
    check(Tokens{1,2,3,4,0,6,7},4);
    check(Tokens{1,2,0,4,5,6},2);
    check(Tokens{1,0,3,4},0);
    check(ids,0);
    z.publish();CHECK(z.retained()==CheckpointState{});
}
void rotation() {
    Tokens seq(260);
    for (Count i=0;i<seq.size();++i) seq[i]=static_cast<Token>(i%31);
    for (auto select:{kv::oldest_leaf,kv::scan_leaf}) {
        for (Count slots:{1u,2u,3u,64u}) for (Count room:{1u,10u,150u,65536u}) {
            kv::Prefix live;
            start(live,seq);
            kv::Journal z({index+room*cost,slots,1},{select});
            std::vector<Count> lengths;
            Count used=0;
            for (Count n=1;n<seq.size();++n) {
                append(live,seq,n);
                const bool fit=n<=room && (slots==1 || lengths.empty() || n+lengths[0]<=room);
                if (fit) {
                    while (lengths.size()==slots || used+n>room) {
                        auto where=lengths.begin()+(slots>1 ? 1 : 0);
                        used-=*where;lengths.erase(where);
                    }
                    lengths.push_back(n);used+=n;
                }
                CHECK(z.capture(live,{})==fit);
                z.publish();
                CHECK(z.retained().bytes==used*cost && z.retained().count==lengths.size());
                CHECK(z.retained().latest==(lengths.empty()?0:lengths.back()));
                CHECK(z.retained().bytes+index<=z.config().bytes);
            }
            while (!lengths.empty()) {
                const auto n=lengths.back();
                kv::Prefix backup;start(backup,seq);
                CHECK(z.restore(seq,backup,{}) && backup.size()==n);
                lengths.pop_back();
                z.filter(Prompt{seq}.first(n));
            }
            z.publish();CHECK(!z.retained().count && !z.retained().bytes);
        }
    }
}
std::unique_ptr<float[]> fail(Count) { throw std::bad_alloc{}; }
Count invalid(std::span<const std::uint16_t>) noexcept {return 0;}
void failures() {
    const Tokens ids{1,2,3,4,5,6,7};
    kv::Prefix live;
    start(live,ids);append(live,ids,1);
    kv::Journal weak({limit},{kv::oldest_leaf,fail});
    CHECK(!weak.capture(live,{}));weak.publish();
    CHECK(weak.retained()==CheckpointState{} && live.size()==1);
    kv::Journal z({limit,2,1},{invalid});
    CHECK(z.capture(live,{}));
    std::stop_source stop;stop.request_stop();
    append(live,ids,2);
    reject([&]{(void)z.capture(live,stop.get_token());},Error::cancelled);
    CHECK(z.capture(live,{}));
    append(live,ids,3);
    reject([&]{(void)z.capture(live,{});},Error::internal_error);
    kv::Prefix broken({kv::linear,fail});start(broken,ids);
    reject([&]{(void)z.restore(ids,broken,{});},Error::allocation_failed);
    CHECK(!broken.size());
    kv::Prefix other;start(other,ids,2);
    reject([&]{(void)z.restore(ids,other,{});},Error::internal_error);
    start(other,ids);
    reject([&]{(void)z.restore(ids,other,stop.get_token());},Error::cancelled);
    reject([&]{(void)z.restore(Tokens{1,0,3},other,{});},Error::internal_error);
    CHECK(!other.size() && z.restore(ids,other,{}));
    reject([&]{(void)z.restore(ids,other,{});},Error::internal_error);
    z.clear();z.clear();CHECK(z.retained()==CheckpointState{});
}
void run(int group) {
    switch (group) {
    case 1:budget();break;
    case 2:restore();break;
    case 3:rotation();break;
    case 4:failures();break;
    default:CHECK(false);
    }
}
}
int main(int argc,char** argv) {return test::run(argc,argv,4,run);}

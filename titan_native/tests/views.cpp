#include "nexus_next/index_hash.hpp"
#include "nexus_next/index_tree.hpp"
#include "assertions.hpp"
#include <array>
#include <barrier>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace {
using namespace nexus::next::v1;
using E=ViewError;
constexpr auto top=std::numeric_limits<Count>::max();
constexpr auto addr=static_cast<Count>(std::numeric_limits<std::ptrdiff_t>::max());
constexpr Bytes b(Count n) { return Bytes{n}; }
constexpr ViewConfig cfg(Count cap=128,bool retain=false) {
    return {b(65536),b(cap),b(64),b(64),retain};
}
constexpr ViewMatrix matrix(Count start,Count rows=1,Count count=1,Count step=64) {
    return {b(start),b(1),b(step),rows,count};
}
struct Track {
    std::vector<std::uint8_t> region;
    bool available=true,miss=false,stuck=false;
    Count opens{},closes{},live{};
    explicit Track(std::size_t n=65536):region(n) {
        for (std::size_t i=0;i<n;++i) region[i]=static_cast<std::uint8_t>((i+31*i/64)%251);
    }
};
struct Source {
    static constexpr int version=1;
    Track* t;
    bool ready() const noexcept { return t->available; }
    const std::uint8_t* map(Segment s) noexcept {
        if (t->miss || s.start>=t->region.size() || s.length>t->region.size()-s.start) return nullptr;
        ++t->opens; t->live+=s.charge;
        return t->region.data()+s.start;
    }
    bool unmap(const std::uint8_t* p,Segment s) noexcept {
        if (t->stuck || p!=t->region.data()+s.start || t->live<s.charge) return false;
        ++t->closes; t->live-=s.charge;
        return true;
    }
};
using A=FileWindow<Source,HashViews>;
using B=FileWindow<Source,TreeViews>;
IdGrid packed(std::span<const std::int32_t> ids) {
    return {{ids.size(),1,b(4),b(4*ids.size())},std::as_bytes(ids)};
}
template<class W>
auto select(W& w,ViewMatrix shape,std::initializer_list<std::int32_t> ids) {
    return w.routed(shape,packed({ids.begin(),ids.size()}));
}
ViewReport measured(ViewReport value) { value.open_ns=0; return value; }

void contracts() {
    struct Bad : Source { static void* map(Segment); };
    struct Other { enum {version=2}; };
    static_assert(!ViewSourceV1<Bad> && !ViewSourceV1<Other> && ViewSourceV1<Source>);
    static_assert(ViewIndexV1<HashViews> && ViewIndexV1<TreeViews> && !ViewIndexV1<Other>);
    static_assert(!std::is_copy_constructible_v<A> && !std::is_copy_assignable_v<A> &&
                  !std::is_move_constructible_v<A> && !std::is_move_assignable_v<A>);
    CHECK(view_reason(E::none)==nullptr);
    CHECK(std::string_view(view_reason(E::allocation))=="expert_window_allocation");
}
void bad_config() {
    Track t;
    auto unavailable=[&](ViewConfig q) {
        bool denied=false;
        try { A a(q,{&t}); }
        catch (const std::runtime_error& x) { denied=std::string_view{x.what()}=="expert_window_unavailable"; }
        CHECK(denied && t.opens==0);
    };
    auto q=cfg();
    unavailable(cfg(0));
    q.file={}; unavailable(q);
    q=cfg(); q.page={}; unavailable(q);
    q=cfg(); q.granularity={}; unavailable(q);
    q=cfg(); q.granularity=b(96); unavailable(q);
    t.available=false; unavailable(cfg());
}
void geometry() {
    auto q=cfg(); q.file=b(1048576);
    const std::array<std::int32_t,1> id{0};
    const auto plan=[&](ViewMatrix m){ return plan_views(q,m,packed(id),false); };
    CHECK(!plan(matrix(0,0)));
    CHECK(!plan(matrix(0,1,0)));
    CHECK(!plan(matrix(0,1,4097)));
    CHECK(plan(matrix(0,1,4096)));
    CHECK(plan(matrix(1048575)));
    CHECK(plan(matrix(1048576)).error()==E::layout);
    CHECK(plan(matrix(1048575,2)).error()==E::range);
    CHECK(plan(matrix(1048575,1,2)).error()==E::range);
    CHECK(plan(matrix(0,2,2,top)).error()==E::range);
    CHECK(plan({b(0),b(top),b(top),2,1}).error()==E::layout);
    CHECK(plan({b(0),b(0),b(1),1,1}).error()==E::layout);
    CHECK(plan_views(q,matrix(0,1,2),{},true).error()==E::dense_layout);
}
void alignment() {
    ViewConfig q{b(top),b(top),b(4096),b(65536),false};
    CHECK(aligned_view(q,65540,64)==Segment{65536,68,4096,4});
    CHECK(aligned_view(q,65535,2)==Segment{0,65537,69632,65535});
    CHECK(!aligned_view(q,top,1));
    CHECK(!aligned_view(q,top-5,6));
    CHECK(!aligned_view(q,0,addr+1));
    CHECK(aligned_view(q,top-1,1)->charge==65536);
    for (Count key=0;key<192000;key+=101) for (Count len:{1U,65U,4095U,4096U,65535U}) {
        auto actual=aligned_view(q,key,len);
        const auto start=(key/65536)*65536;
        CHECK(actual && actual->start==start && actual->length==key-start+len);
        CHECK(actual->charge==((key+len-start+4095)/4096)*4096);
    }
}
void id_grid() {
    std::array<std::byte,35> memory{};
    const std::array<std::int32_t,4> ids{3,-1,0,1};
    for (std::size_t i=0;i<4;++i) std::memcpy(memory.data()+1+(i/2)*19+(i%2)*7,&ids[i],4);
    IdGrid grid{{2,2,b(7),b(19)},std::span<const std::byte>{memory}.subspan(1,30)};
    auto w=matrix(0,1,4);
    auto plan=plan_views(cfg(),w,grid,false);
    CHECK(plan && plan->used==3 && plan->ids[0]==3 && plan->ids[1]==0 && plan->ids[2]==1);
    grid.data=grid.data.first(29);
    CHECK(plan_views(cfg(),w,grid,false).error()==E::range);
    CHECK(id_extent({2,1,b(top),b(8)}).error()==E::range);
    CHECK(id_extent({1,3,b(4),b(top)}).error()==E::range);
    CHECK(!id_extent({2,1,b(0),b(8)}));
    CHECK(!id_extent({0,1,b(4),b(4)}));
    CHECK(!id_extent({2,2,b(1),b(1)}));
    CHECK(id_extent({1,1,b(0),b(0)})==4);
}
void ids() {
    Track t;
    A a(cfg(),{&t});
    auto m=matrix(3,3,4);
    auto r=select(a,m,{0,0,-1,2,0});
    CHECK(r && (*r)[0]==t.region.data()+3 && (*r)[2]==t.region.data()+131 && !(*r)[1] && !(*r)[3]);
    CHECK(t.opens==2 && a.report().selected==2);
    CHECK(select(a,m,{0,4}).error()==E::router);
    CHECK(select(a,m,{-2}).error()==E::router);
    r=select(a,m,{-1,-1});
    CHECK(r && !(*r)[0] && !(*r)[1] && !(*r)[2] && !(*r)[3]);
    CHECK(a.report().selected==2 && t.opens==2 && !t.closes);
}
void admission() {
    Track t;
    A a(cfg(),{&t});
    auto m=matrix(0,64,4);
    CHECK(select(a,m,{0,1}));
    auto before=a.report();
    CHECK(select(a,m,{2,3,1,3}).error()==E::too_small);
    CHECK(a.report().rejected==1 && a.report().required_peak==192 && a.report().live==128);
    CHECK(t.closes==0 && t.opens==2 && a.report().selected==before.selected);
    CHECK(select(a,m,{1,0}) && a.report().hits==2);
    CHECK(select(a,matrix(1,64,4),{0,1}).error()==E::too_small);
    CHECK(a.report().required_peak==256);
}
void pinned() {
    Track t;
    A a(cfg(),{&t});
    auto m=matrix(0,48,4);
    CHECK(select(a,m,{0,1}));
    auto r=select(a,m,{2,0});
    CHECK(r && !(*r)[1] && (*r)[0]==t.region.data() && (*r)[2]==t.region.data()+128);
    CHECK(t.opens==3 && t.closes==1 && a.report().hits==1);
    CHECK(select(a,m,{0,2}) && a.report().hits==3);
}
void alias() {
    Track t;
    B a(cfg(),{&t});
    CHECK(a.dense(matrix(0,31)));
    CHECK(a.dense(matrix(0,32)).error()==E::alias);
    CHECK(a.error()==E::alias && a.report().selected==1 && t.opens==1 && !t.closes);
    a.clear_error();
    CHECK(!view_reason(a.error()));
    CHECK(a.dense(matrix(0,31)) && a.report().hits==1);
}
void sketch() {
    view_detail::Scores scores;
    for (int i=0;i<32767;++i) scores.touch(0);
    CHECK(scores.value(0)==255 && scores.value(1)==255);
    scores.touch(64);
    CHECK(scores.value(0)==127 && scores.value(64)==1);
    Count value=top-1; view_detail::increase(value,2); CHECK(value==top);
    Track t;
    {
        A a(cfg(),{&t});
        CHECK(a.dense(matrix(0)) && a.dense(matrix(0)) && a.dense(matrix(64)));
        CHECK(a.dense(matrix(128)) && a.report().rescued==1);
        CHECK(a.dense(matrix(0)) && a.report().hits==2);
    }
    CHECK(t.opens==t.closes);
    {
        const ViewConfig q{b(65536),b(65536),b(1),b(1),false};
        A a(q,{&t});
        bool ok=true;
        for (Count i=0;i<=max_views;++i) {
            auto ptr=a.dense(matrix(i,1,1,1));
            ok=ok && ptr && *ptr==t.region.data()+i;
        }
        CHECK(ok && a.report().views==max_views && a.report().evicted==1);
        CHECK(a.report().live==max_views && a.report().peak==max_views);
    }
    CHECK(t.opens==t.closes && t.live==0);
}
void anchor() {
    Track t;
    A a(cfg(256,true),{&t});
    CHECK(a.dense(matrix(4,128,1,128)));
    for (Count key=192;key<768;key+=64) CHECK(a.dense(matrix(key)));
    CHECK(a.report().anchor_charge==192 && a.report().anchor_bytes==128 && a.report().hits==0);
    CHECK(a.dense(matrix(4,128,1,128)) && a.report().anchor_hits==1);
    CHECK(a.dense(matrix(192,128,1,128)) && !a.report().anchor_charge && a.report().anchor_fallbacks==1);
    B cyclic(cfg(256,true),{&t});
    for (int pass=0;pass<3;++pass) for (Count key=0;key<384;key+=64) CHECK(cyclic.dense(matrix(key,64)));
    CHECK(cyclic.report().hits>=6 && cyclic.report().rescued>0);
    B routed(cfg(256,true),{&t});
    CHECK(select(routed,matrix(5,128,1,128),{0}) && !routed.report().anchor_charge);
}
void io_faults() {
    Track t;
    {
        A a(cfg(64),{&t});
        CHECK(a.dense(matrix(0)));
        t.stuck=true;
        CHECK(a.dense(matrix(64)).error()==E::unmap);
        CHECK(a.report().views==1 && a.report().live==64 && a.report().evicted==0 && !t.closes);
        t.stuck=false;
        CHECK(a.dense(matrix(0)) && a.report().hits==1);
        t.miss=true;
        CHECK(a.dense(matrix(64)).error()==E::map);
        CHECK(t.live==0 && a.report().live==0 && a.report().views==0 && t.closes==1);
        t.miss=false;
        CHECK(a.dense(matrix(64)) && a.error()==E::none);
    }
    CHECK(t.opens==t.closes && t.live==0);
}
struct ThrowIndex {
    static constexpr int version=1;
    static inline thread_local bool fail=true;
    struct Table : public TreeViews::Table {
        auto emplace(Count key,view_detail::Link iter) {
            if (fail) throw std::bad_alloc{};
            return TreeViews::Table::emplace(key,iter);
        }
    };
    static void remove(Table& table,Count key) noexcept { table.erase(key); }
};
void metadata() {
    Track t;
    {
        FileWindow<Source,ThrowIndex> w(cfg(),{&t});
        ThrowIndex::fail=true;
        CHECK(w.dense(matrix(0)).error()==E::allocation);
        CHECK(!t.opens && !t.live && !w.report().views && w.report().failures==1);
        ThrowIndex::fail=false;
        CHECK(w.dense(matrix(0)) && t.opens==1 && t.live==64);
    }
    CHECK(t.closes==1 && t.live==0);
}
void index_swap() {
    Track x,y;
    A left(cfg(320),{&x}); B right(cfg(320),{&y});
    auto m=matrix(7,22,32);
    for (int i=0;i<1024;++i) {
        auto l=select(left,m,{i%32,(i*17)%32,(i+2)%32,-1});
        auto r=select(right,m,{i%32,(i*17)%32,(i+2)%32,-1});
        CHECK(l && r && measured(left.report())==measured(right.report()));
        for (std::size_t n=0;n<32;++n) {
            const auto* p=(*l)[n]; const auto* q=(*r)[n];
            CHECK((!p && !q) || (p && q && !std::memcmp(p,q,22)));
        }
    }
}
void experts() {
    constexpr std::size_t n=max_experts,step=128;
    Track t(n*step);
    std::vector<std::int32_t> order(n);
    for (std::size_t i=0;i<n;++i) order[i]=static_cast<std::int32_t>(n-1-i);
    A a({b(n*step),b(n*128),b(64),b(128),false},{&t});
    auto r=a.routed(matrix(60,8,n,step),packed(order));
    CHECK(r && a.report().selected==n && a.report().live==n*128 && a.report().required_peak==n*128);
    for (std::size_t i=0;i<n;++i) CHECK((*r)[i]==t.region.data()+60+i*step);
}
void file_views() {
#if defined(__unix__) || defined(__APPLE__)
    struct Close { void operator()(std::FILE* f) const noexcept { static_cast<void>(std::fclose(f)); } };
    std::unique_ptr<std::FILE,Close> f{std::tmpfile()};
    CHECK(f);
    const auto page=static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    CHECK(page>0 && page<=1048576);
    Track contents(10*page);
    CHECK(std::fwrite(contents.region.data(),1,contents.region.size(),f.get())==contents.region.size());
    CHECK(std::fflush(f.get())==0);
    {
        auto q=FileViewSource::config(b(contents.region.size()),b(3*page),false);
        FileWindow<FileViewSource,TreeViews> win(q,{fileno(f.get())});
        for (int i=0;i<40;++i) {
            const auto k=static_cast<std::size_t>(i%8)*page+7;
            auto p=win.dense(matrix(k,page,1,page));
            CHECK(p && !std::memcmp(*p,contents.region.data()+k,page));
        }
        CHECK(win.report().evicted==39 && win.report().peak==2*page);
    }
    std::rewind(f.get());
    std::vector<std::uint8_t> copy(contents.region.size());
    CHECK(std::fread(copy.data(),1,copy.size(),f.get())==copy.size() && copy==contents.region);
#else
    CHECK(!FileViewSource{}.ready());
    std::cout << "X16 POSIX temporary file NOT RUN; requires platform integration test\n";
#endif
}
void series() {
    Track t;
    A a(cfg(512),{&t});
    const auto m=matrix(3,63,64);
    std::uint32_t random=4231;
    for (int i=0;i<5000;++i) {
        std::array<std::int32_t,8> ids{};
        std::array<bool,64> seen{};
        std::size_t unique=0;
        for (auto& id:ids) {
            random=random*1664525U+1013904223U;
            id=static_cast<std::int32_t>((random>>20U)%static_cast<unsigned>((i%11)+1));
            const auto n=static_cast<std::size_t>(id);
            if (!seen[n]) { seen[n]=true; ++unique; }
        }
        auto before=a.report();
        auto r=a.routed(m,packed(ids));
        const auto after=a.report();
        CHECK(after.peak<=512 && after.live==t.live && after.opened_charged-after.evicted_charged==after.live);
        if (unique>4) {
            CHECK(!r && r.error()==E::too_small && after.rejected==before.rejected+1 &&
                  after.opened==before.opened && after.hits==before.hits && after.evicted==before.evicted);
        } else {
            CHECK(r && after.selected-before.selected==unique && after.hits+after.opened==after.selected);
            for (std::size_t n=0;n<64;++n) CHECK((*r)[n]==(seen[n]?t.region.data()+3+n*64:nullptr));
        }
    }
}
void parallel() {
    constexpr std::size_t count=8;
    std::barrier start{static_cast<std::ptrdiff_t>(count)};
    std::array<bool,count> good{};
    {
        std::array<std::jthread,count> threads;
        for (std::size_t w=0;w<count;++w) threads[w]=std::jthread([&,w] {
            Track t;
            bool ok=true;
            {
                A window(cfg(),{&t});
                start.arrive_and_wait();
                for (std::size_t j=0;j<800;++j) {
                    const auto n=(j+w)%32;
                    auto ptr=window.dense(matrix(n*64+1,32));
                    ok=ok && ptr && *ptr==t.region.data()+n*64+1 && window.report().live<=128;
                }
            }
            good[w]=ok && t.opens==t.closes && !t.live;
        });
    }
    for (auto value:good) CHECK(value);
}
void run(int id) {
    constexpr std::array<void(*)(),18> tasks{contracts,bad_config,geometry,alignment,id_grid,ids,admission,
        pinned,alias,sketch,anchor,io_faults,metadata,index_swap,experts,file_views,series,parallel};
    tasks.at(static_cast<std::size_t>(id-1))();
}
}
int main(int argc,char** argv) { return test::run(argc,argv,18,run); }

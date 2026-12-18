#include "nexus_next/state.hpp"
#include "history_fixture.hpp"
#include "assertions.hpp"
#include <array>
#include <barrier>
#include <thread>
#include <type_traits>

namespace {
using namespace fixture;
using Machine=Controller<ScalarPrefix,Hash>;
using Alt=Controller<BlockPrefix,Hash>;
using namespace std::string_view_literals;

enum class Fault {none,short_save,short_load,allocation,length,position,trim,shifted,throw_load,interrupt};
struct Backend:StateV1 {
    std::size_t n=0,available=ample;
    int cleared=0,saved=0,loaded=0,trims=0;
    Fault issue=Fault::none;
    Image bytes;
    void stage(std::size_t count) {n=count;bytes=encode(n);}
    std::size_t room() const override {return available;}
    std::size_t length() const override {return issue==Fault::length?max_bytes:bytes.size();}
    std::size_t save(std::span<std::uint8_t> dst) override {
        ++saved;
        if (issue==Fault::allocation) throw std::bad_alloc();
        if (issue==Fault::interrupt) throw std::runtime_error("cancelled");
        if (dst.size()!=bytes.size()) return 0;
        std::copy(bytes.begin(),bytes.end(),dst.begin());
        return dst.size()-(issue==Fault::short_save?1U:0U);
    }
    std::size_t restore(BytesView src) override {
        ++loaded;
        if (issue==Fault::throw_load) throw std::bad_alloc();
        if (src.size()<16) return 0;
        std::uint32_t count=0;
        std::memcpy(&count,src.data()+12,sizeof(count));
        n=count;
        bytes.assign(src.begin(),src.end());
        return src.size()-(issue==Fault::short_load?1U:0U);
    }
    std::int64_t first() const override {return issue==Fault::shifted?1:0;}
    std::int64_t last() const override {return static_cast<std::int64_t>(n)-(issue==Fault::position?0:1);}
    bool remove_after(std::size_t kept) override {
        ++trims;
        if (issue==Fault::trim || kept>n) return false;
        n=kept;return true;
    }
    void synchronize_and_clear() noexcept override {++cleared;n=0;bytes.clear();}
};
struct OtherBackend final:Backend {
    std::size_t save(std::span<std::uint8_t> dst) override {
        ++saved;
        const auto fresh=encode(n);
        if (fresh.size()!=dst.size()) return 0;
        std::memcpy(dst.data(),fresh.data(),fresh.size());
        return fresh.size();
    }
};
constexpr auto on=Reuse{true,true,false},only=Reuse{true,true,true};
constexpr Keep keep(bool delta=true) {return {4096,ample,8,delta};}
template<class F> void error(std::string_view message,F&& fn) {
    try {fn();} catch (const std::exception& e){CHECK(message==e.what());return;}
    CHECK(false);
}
template<class T> void stage(T& c,Backend& state,std::size_t n) {
    state.stage(n); c.active().assign(n,3);
}
template<class T> bool add(T& c,Backend& state,std::size_t n,Image& scratch) {
    stage(c,state,n);
    return c.capture(state,scratch);
}
void contracts() {
    struct Incomplete:StateV1 {};
    static_assert(std::is_abstract_v<Incomplete> && std::is_final_v<Machine>);
    static_assert(!std::is_copy_constructible_v<Alt> && !std::is_move_constructible_v<Machine>);
    CHECK(StateV1::version==1 && Machine::version==1 && Alt::version==1);
    for (unsigned flags=0;flags<8;++flags) CHECK(trim_safe(flags&1U,flags&2U,flags&4U)==(flags==0));
    std::uint64_t total=std::numeric_limits<std::uint64_t>::max()-1;
    bump(total); bump(total);
    CHECK(total==std::numeric_limits<std::uint64_t>::max());
}
void prefix() {
    Machine c(keep()); Backend io;
    for (std::size_t n:{0U,1U,2U,33U,240U}) {
        stage(c,io,120);
        const auto path=c.resume(io,TextIds(n,3),on);
        CHECK((n<2 ? "cold"sv : "kv_prefix"sv)==path);
        CHECK(c.active().size()==(n<2?0U:std::min(n-1,std::size_t{120})) && io.n==c.active().size());
    }
    stage(c,io,7);
    CHECK(c.resume(io,{3,3,7,3},on)=="kv_prefix"sv && c.active().size()==2);
    CHECK(c.resume(io,{3,3,3},Reuse{})=="cold"sv && c.active().empty());
}
void reject_trim() {
    for (auto issue:{Fault::shifted,Fault::trim,Fault::position,Fault::none}) {
        Machine c(keep());Backend io;
        stage(c,io,9); io.issue=issue;
        auto policy=issue==Fault::none?only:on;
        CHECK(c.resume(io,{3,3,3},policy)=="cold"sv);
        CHECK(io.trims==((issue==Fault::shifted || issue==Fault::none)?0:1));
        CHECK(io.cleared==1 && !io.n && c.active().empty());
        stage(c,io,8);
        CHECK(c.resume(io,{3,3,3},{true,false,false})=="cold"sv && !io.n);
    }
}
void mounted() {
    for (bool delta:{false,true}) {
        Machine c(keep(delta));Backend io;Image image;
        for (auto n:{2U,4U,7U}) CHECK(add(c,io,n,image));
        CHECK(c.resume(io,TextIds(8,3),only)=="checkpoint"sv && c.active().size()==7);
        CHECK(c.resume(io,{3,3,3,3,2},only)=="checkpoint"sv && io.bytes==encode(4));
        CHECK(c.resume(io,TextIds(4,3),only)=="checkpoint"sv && io.bytes==encode(2));
        CHECK(io.loaded==3 && !io.trims && !c.counts().fallback);
        CHECK(c.resume(io,{2,3,3},only)=="cold"sv && c.active().empty() && !io.n);
    }
}
void failed_mount() {
    for (bool delta:{false,true}) for (auto issue:{Fault::position,Fault::short_load,Fault::throw_load}) {
        Machine c(keep(delta));Backend io;Image image;
        CHECK(add(c,io,4,image)); io.issue=issue;
        CHECK(c.resume(io,TextIds(5,3),only)=="cold"sv);
        CHECK(!c.size() && !io.n && c.active().empty() && io.loaded==1 && io.cleared==2);
        CHECK(c.counts().fallback==static_cast<unsigned>(delta));
        io.issue=Fault::none;
        CHECK(add(c,io,2,image) && c.resume(io,TextIds(4,3),only)=="checkpoint"sv);
    }
}
void admission() {
    Backend io;Image image;
    Machine off({0,0,9,true});
    CHECK(!add(off,io,3,image) && !off.enabled() && !off.can_cache(true,true));
    for (bool delta:{false,true}) {
        Machine c(keep(delta));
        stage(c,io,2);
        const auto saved=io.saved;
        io.available=io.bytes.size()+7;
        CHECK(!c.capture(io,image));
        io.available=ample; io.issue=Fault::length;
        CHECK(!c.capture(io,image));
        io.issue=Fault::none; io.bytes.clear();
        CHECK(!c.capture(io,image) && io.saved==saved && c.counts().skipped==3);
        CHECK(add(c,io,4,image) && !c.capture(io,image) && io.saved==saved+1);
    }
    CHECK(reserve_size(max_bytes,max_bytes)==max_bytes && reserve_size(100,99)==0);
}
void buffers() {
    Machine c(keep());Backend io;Image buffer;
    CHECK(reserve_size(32,32)==32 && reserve_size(32,33)==33);
    CHECK(reserve_size(30*ample,40*ample)==30*ample+256*1024);
    stage(c,io,5);
    const auto n=io.bytes.size();
    buffer.reserve(n+n/8);
    const auto* address=buffer.data();
    CHECK(c.capture(io,buffer) && buffer.empty());
    Image scratch;
    CHECK(c.archive().read(1,scratch,0)->data()==address);
    CHECK(add(c,io,6,buffer) && buffer.data()==address);
    CHECK(!c.capture(io,buffer) && io.saved==2);
    Machine next(keep());
    Image wide; wide.reserve(n*3);
    CHECK(add(next,io,5,wide));
    CHECK(next.archive().read(1,scratch,0)->capacity()<=n+n/8);
    Machine low(keep());
    stage(low,io,5);
    io.available=n+20;
    CHECK(!low.capture(io,wide) && !low.size()); // no room for cut index after capture
}
void failed_save() {
    for (bool delta:{false,true}) {
        Machine c(keep(delta));Backend io;Image image;
        CHECK(add(c,io,2,image));
        io.issue=Fault::short_save;
        CHECK(!add(c,io,3,image) && c.size()==1);
        io.issue=Fault::allocation;
        CHECK(!add(c,io,4,image) && !c.size() && !image.capacity());
        io.issue=Fault::interrupt;
        error("cancelled",[&]{(void)add(c,io,4,image);});
        io.issue=Fault::none;
        CHECK(add(c,io,5,image) && c.counts().captured==2 && c.counts().skipped==2);
    }
}
void failed_load() {
    for (bool short_room:{false,true}) {
        Machine c(keep()); Backend io; Image buffer;
        CHECK(add(c,io,2,buffer) && add(c,io,3,buffer));
        if (short_room) io.available=c.archive().largest_restore()-1;
        else {
            auto* p=const_cast<Image*>(c.archive().read(2,buffer,0));
            CHECK(p); (*p)[0]^=1;
            error("snapshot_audit_failed",[&]{(void)c.audit(ample,[]{});});
        }
        CHECK(c.resume(io,TextIds(3,3),only)=="cold"sv);
        CHECK(!io.loaded && !c.size() && !io.n && c.counts().fallback==1);
    }
}
void audit() {
    Machine c(keep()),raw(keep(false));Backend io;Image image;
    const auto none=[]{};
    error("delta_required",[&]{(void)raw.audit(ample,none);});
    CHECK(!c.audit(0,none).verified && !c.audit(0,none).scratch);
    CHECK(add(c,io,2,image));
    const auto root=c.audit(0,none);
    CHECK(root.verified==1 && root.scratch==0 && root.bytes==io.bytes.size());
    CHECK(add(c,io,3,image) && add(c,io,6,image));
    const auto need=c.archive().largest_restore();
    error("snapshot_audit_memory",[&]{(void)c.audit(need-1,none);});
    auto controls=0;
    error("timeout",[&]{(void)c.audit(need,[&]{if (++controls==2) throw std::runtime_error("timeout");});});
    const auto later=c.audit(need,none);
    CHECK(controls==2 && later.verified==3 && later.bytes==c.full_bytes() && later.scratch==need);
    CHECK(io.loaded==0 && io.n==6 && c.active().size()==6);
}
void cadence() {
    for (bool enabled:{false,true}) for (bool decode:{false,true}) for (std::size_t stride:{0U,1U,4U,23U}) {
        Cadence cuts{stride,enabled,decode};
        for (std::size_t pos=1;pos<=80;++pos) {
            const bool hit=enabled && stride && pos%stride==0;
            CHECK(cuts.step(pos)==(hit && decode));
            CHECK(cuts.crossed(pos-1,pos,73)==(hit && (decode || pos<73)));
        }
    }
    CHECK(Cadence{7,true,false}.crossed(0,27,64));
    CHECK(!Cadence{4,true,true}.step(0));
}
void names() {
    Machine c(keep());Backend io;Image temp;
    const std::string name(256,'n');
    CHECK(c.enter(io,name,false));
    CHECK(add(c,io,4,temp));
    c.answers().store({{1},{3},"X","stop",2});
    CHECK(!c.enter(io,name,false) && c.answers().get({1},2) && c.size()==1);
    error("namespace_too_long",[&]{(void)c.enter(io,name+"n",false);});
    CHECK(c.active().size()==4 && c.can_cache(true,true));
    CHECK(!c.can_cache(false,true) && !c.can_cache(true,false));
    c.finish(false);
    CHECK(!c.size() && c.active().empty() && c.answers().get({1},2));
    CHECK(!c.enter(io,name,true) && !c.answers().get({1},2) && !io.n);
    CHECK(add(c,io,3,temp));
    CHECK(c.enter(io,"other",false) && !c.size() && c.active().empty());
    CHECK(c.counts().captured==2);
}
template<class C,class T>
std::vector<std::size_t> replay(C& controller,T& provider) {
    std::vector<std::size_t> values; Image temp;
    for (std::size_t n=1;n<80;++n) {
        values.push_back(add(controller,provider,n,temp));
        const auto route=controller.resume(provider,TextIds(n+2,3),n%3 ? only:on);
        values.push_back(route=="checkpoint"sv ? 1U : route=="kv_prefix"sv ? 2U : 0U);
        values.push_back(controller.active().size());
        values.push_back(controller.full_bytes());
        values.push_back(controller.counts().captured);
    }
    return values;
}
void substitute() {
    for (bool delta:{false,true}) {
        Machine a(keep(delta)); Alt b(keep(delta)); Backend x;OtherBackend y;
        const auto expected=replay(a,x);
        CHECK(expected==replay(b,y) && x.loaded==y.loaded && x.saved==y.saved);
        CHECK(x.loaded>0 && x.saved==79 && a.size()==8 && b.size()==8);
    }
}
void concurrent() {
    constexpr std::size_t count=8;
    std::barrier start{static_cast<std::ptrdiff_t>(count)};
    std::array<bool,count> good{};
    {
        std::array<std::jthread,count> threads;
        for (std::size_t i=0;i<count;++i) threads[i]=std::jthread([&,i]{
            Alt c(keep(i%2!=0));Backend io; Image buf;
            start.arrive_and_wait();
            bool ok=c.enter(io,std::to_string(i),false);
            for (std::size_t n=1;n<=60;++n) {
                io.stage(n);c.active().assign(n,static_cast<Id>(i));
                ok=ok && c.capture(io,buf) && c.resume(io,TextIds(n+1,static_cast<Id>(i)),only)=="checkpoint"sv;
            }
            good[i]=ok && io.loaded==60 && c.counts().captured==60;
        });
    }
    for (auto value:good) CHECK(value);
}
void run(int id) {
    constexpr std::array<void(*)(),14> tasks{contracts,prefix,reject_trim,mounted,failed_mount,admission,
        buffers,failed_save,failed_load,audit,cadence,names,substitute,concurrent};
    tasks.at(static_cast<std::size_t>(id-1))();
}
}
int main(int argc,char** argv) {return test::run(argc,argv,14,run);}

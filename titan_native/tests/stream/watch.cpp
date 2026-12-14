#include "titan/watch.hpp"
#include "titan/session_frame.hpp"
#include "../assertions.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <semaphore>
#include <string>
#include <thread>
#include <unistd.h>

namespace {
namespace svc=titan::service::v1;
namespace live=titan::live::v1;
namespace g=nexus::next::v1::guard;
using R=g::Reason;
using M=g::Marker;
using namespace std::chrono_literals;

template<class Rule>
void language() {
    using E=svc::Error;
    using A=svc::Action;
    auto normal=svc::parse_live(R"({"max_tokens":1,"prompt":"X"})");
    CHECK(normal && svc::admit<Rule>(*normal)==A::generate);
    CHECK(!normal->flags.stream && normal->flags.timeout_ms==120000);
    for (const auto n:{1,120000,86'400'000}) {
        auto line=std::string(R"({"prompt":"X","max_tokens":3,"stream":true,"timeout_ms":)")
                +std::to_string(n)+"}";
        auto request=svc::parse_live(line);
        CHECK(request && svc::admit<Rule>(*request)==A::generate);
        CHECK(request->flags.timeout_ms==n && request->flags.stream);
        auto v1=svc::parse(line);
        CHECK(!v1 && v1.error()==E::invalid_json_fields);
    }
    for (const auto* n:{"0","86400001","-1","+1","123.0","3e4","01","true","null","\"12\"",
                       "18446744073709551615","18446744073709551616"}) {
        auto line=std::string(R"({"prompt":"X","max_tokens":3,"timeout_ms":)")+n+"}";
        auto parsed=svc::parse_live(line);
        CHECK(!parsed && parsed.error()==E::invalid_json_fields);
    }
    for (auto key:{"stream","timeout_ms"}) {
        auto line=std::string(R"({"op":"reset",")")+key+"\":";
        line+=std::string_view(key)=="stream" ? "false}" : "120000}";
        auto no=svc::parse_live(line);
        CHECK(no && svc::admit<Rule>(*no)==std::unexpected(E::invalid_json_fields));
    }
    auto old=svc::parse(R"({"prompt":"X","max_tokens":2,"stream":true})");
    CHECK(old && svc::admit<Rule>(*old)==std::unexpected(E::not_implemented));
    auto chat=svc::parse_live(R"({"prompt":"X","max_tokens":2,"stream":true,"chat":true})");
    CHECK(chat && svc::admit<Rule>(*chat)==std::unexpected(E::not_implemented));
    for (auto line:{R"({"timeout_ms":1,"timeout_\u006ds":1})",R"({"stream":false,"stream":true})",
                   R"({"stream":1})",R"({"cancel_file":"a"})","{\"prompt\":\"\xFF\"}"})
        CHECK(!svc::parse_live(line));
}
struct Fake final : g::ProbeV1 {
    std::atomic<g::Tick> tick{};
    std::atomic<M> flag{M::absent};
    std::atomic<bool> broken_clock{},broken_marker{};
    std::atomic<unsigned> visits{};
    g::Tick now() override {
        ++visits;
        if (broken_clock) throw 1;
        return tick.load();
    }
    M marker() override {
        if (broken_marker) throw 1;
        return flag.load();
    }
    g::Host host() override { throw 1; }
    nexus::next::v1::Bytes gpu_free() override { throw 1; }
};
void edge() {
    Fake f;
    for (int n:{0,-1,86'400'001}) {
        auto invalid=live::Watch::start(f,false,n);
        CHECK(!invalid && invalid.error()==R::invalid_limits);
    }
    auto refused=[&](bool marker,R why){
        auto result=live::Watch::start(f,marker,1);
        CHECK(!result && result.error()==why);
    };
    f.broken_clock=true;
    refused(false,R::clock_error);
    f.broken_clock=false;
    f.broken_marker=true;
    refused(true,R::cancel_channel_error);
    f.broken_marker=false;
    f.flag=M::present;
    refused(true,R::cancelled);
    auto off=live::Watch::start(f,false,1);
    CHECK(off && (*off)->finish()==R::ok);
    CHECK(!(*off)->token().stop_requested());
    f.flag=M::absent;
    for (auto reason:{R::ok,R::deadline,R::clock_error,R::cancelled,R::cancel_channel_error}) {
        f.tick=123;
        auto run=live::Watch::start(f,true,1);
        CHECK(run);
        auto token=(*run)->token();
        CHECK(!token.stop_requested());
        if (reason==R::deadline) f.tick=123+g::ns_per_ms;
        else if (reason==R::clock_error) f.tick=122;
        else if (reason==R::cancelled) f.flag=M::present;
        else if (reason==R::cancel_channel_error) f.flag=M::failed;
        else f.tick=122+g::ns_per_ms;
        CHECK((*run)->finish()==reason);
        CHECK(token.stop_requested()==(reason!=R::ok));
        f.flag=M::absent;
        f.tick=0;
        CHECK((*run)->finish()==reason);
    }
}
void threaded() {
    Fake f;
    for (int n=0;n<12;++n) {
        f.flag=M::absent;
        f.tick=0;
        const R why=n%2 ? R::deadline : R::cancelled;
        auto run=live::Watch::start(f,true,30);
        CHECK(run);
        std::binary_semaphore stopped{0};
        std::stop_callback seen((*run)->token(),[&]{stopped.release();});
        if (why==R::cancelled) f.flag=M::present;
        f.tick=(why==R::cancelled ? 20 : 30)*g::ns_per_ms;
        CHECK(stopped.try_acquire_for(5s));
        f.flag=M::failed;
        f.tick=31*g::ns_per_ms;
        CHECK((*run)->finish()==why);
        CHECK((*run)->token().stop_requested());
        auto later=live::Watch::start(f,false,200);
        CHECK(later && !(*later)->token().stop_requested());
        // Deliberately leave the next scope without finish. Its watcher must still join.
    }
    auto calls=f.visits.load();
    std::this_thread::sleep_for(5ms);
    CHECK(f.visits==calls);
}
void files() {
    namespace fs=std::filesystem;
    char pattern[]="/tmp/titan-live-XXXXXX";
    const auto* dir=::mkdtemp(pattern);
    CHECK(dir);
    const auto root=fs::path(dir);
    const auto parent=root/"client";
    const auto marker=parent/"cancel";
    auto count=[] { return std::distance(fs::directory_iterator("/proc/self/fd"),fs::directory_iterator{}); };
    auto before=count();
    {
        auto off=live::Channel::open(std::nullopt);
        CHECK(off && !(*off)->has_marker() && (*off)->marker()==M::absent);
        for (auto bad:{"",".","..","folder/","./.","./.."})
            CHECK(!live::Channel::open(bad));
        CHECK(!live::Channel::open(std::string_view("z\0z",3)));
        CHECK(!live::Channel::open(marker.string()));
        CHECK(fs::create_directory(parent));
        auto endpoint=live::Channel::open(marker.string());
        CHECK(endpoint && (*endpoint)->has_marker());
        CHECK((*endpoint)->marker()==M::absent);
        {std::ofstream out(marker);out<<"client";}
        CHECK((*endpoint)->marker()==M::present);
        std::string s;
        {std::ifstream in(marker);in>>s;}
        CHECK(s=="client" && fs::remove(marker));
        CHECK(fs::create_directory(marker));
        CHECK((*endpoint)->marker()==M::failed);
        CHECK(!live::Channel::open(marker.string()));
        CHECK(fs::remove(marker));
        fs::create_symlink("not-a-marker",marker);
        CHECK((*endpoint)->marker()==M::failed && fs::remove(marker));
        CHECK((*endpoint)->marker()==M::absent);
        CHECK(fs::remove(parent));
        CHECK((*endpoint)->marker()==M::failed);
        CHECK(fs::create_directory(parent));
        CHECK((*endpoint)->marker()==M::failed);
        CHECK(fs::remove(parent));
    }
    CHECK(count()==before && fs::remove(root));
}
void group(int id) {
    switch(id) {
    case 1: language<svc::route::Scan>();language<svc::route::ByLength>();break;
    case 2: edge();break;
    case 3: threaded();break;
    case 4: files();break;
    default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) {return test::run(argc,argv,4,group);}

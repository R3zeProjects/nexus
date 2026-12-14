#include "nexus_next/guard.hpp"
#include "assertions.hpp"
#include <array>
#include <barrier>
#include <latch>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
using namespace nexus::next::v1;
using namespace nexus::next::v1::guard;
using R=Reason;
constexpr auto ms=ns_per_ms;
constexpr auto top=std::numeric_limits<Tick>::max();
constexpr auto high=std::numeric_limits<Count>::max();
constexpr Bytes b(Count n) {return Bytes{n};}
constexpr Thresholds all{b(20),b(10),b(17),true};

struct Stub:ProbeV1 {
    Tick time{};
    Marker flag{};
    Host memory{b(20),b(10)};
    Bytes free{b(17)};
    bool bad_time{}, bad_file{};
    int fail_host{},fail_gpu{};
    std::atomic<int> clocks{}, markers{}, hosts{}, devices{};
    Tick now() override {++clocks; if (bad_time) throw 3; return time;}
    Marker marker() override {++markers; if (bad_file) throw 4; return flag;}
    static void fail(int n) {if (n==1) throw std::bad_alloc(); if (n) throw 5;}
    Host host() override {++hosts; fail(fail_host); return memory;}
    Bytes gpu_free() override {++devices; fail(fail_gpu); return free;}
};
struct Pause final:Stub {
    std::latch entered{1}, release{1};
    Marker marker() override {
        if (++markers == 1) {
            entered.count_down();
            release.wait();
        }
        return flag;
    }
};
struct Wrong:ProbeV1 {static constexpr int version=2;};
struct WrongClock {static constexpr int version=2; static bool expired(Tick,Tick,Tick) noexcept;};
static_assert(ClockV1<Elapsed> && ClockV1<Absolute> && !ClockV1<WrongClock>);
static_assert(!std::is_copy_constructible_v<Gate> && !std::is_move_constructible_v<Gate>);
static_assert(!std::is_copy_assignable_v<Gate> && !std::is_move_assignable_v<Gate>);
static_assert(noexcept(std::declval<Gate&>().check({})));
static_assert(noexcept(std::declval<Gate&>().poll()));
static_assert(sizeof(Count)==8);

template<class T>
void cases(int n) {
    constexpr auto rule=std::in_place_type<T>;
    Stub p;
    Gate g{rule,p,true};
    switch(n) {
    case 1:
        CHECK(Gate::version==1 && ProbeV1::version==1 && max_timeout_ms==86'400'000);
        CHECK(g.begin(max_timeout_ms)==R::ok);
        CHECK(g.begin(-1)==R::invalid_limits && g.begin(max_timeout_ms+1)==R::invalid_limits);
        CHECK(g.begin(std::numeric_limits<int>::max())==R::invalid_limits);
        p.time=ms*max_timeout_ms-1;
        CHECK(g.poll()==R::ok);
        ++p.time;
        CHECK(g.poll()==R::deadline && g.begin(-2)==R::invalid_limits && g.poll()==R::deadline);
        CHECK(g.begin(0)==R::ok && g.poll()==R::ok);
        break;
    case 2:
        for (const int delay:{0,1,100,86'400'000}) {
            for (const int offset:{-1,0,1}) {
                p.time=345;
                CHECK(g.begin(delay)==R::ok);
                p.time+=delay ? ms*delay+offset : top-345;
                CHECK(g.poll()==((delay && offset>=0)?R::deadline:R::ok));
            }
        }
        break;
    case 3:
        for (auto start:{first_tick,Tick{-1234567},Tick{-1},Tick{0},top-ms}) {
            p.time=start;
            CHECK(g.begin(1)==R::ok && g.poll()==R::ok);
            p.time+=ms-1;
            CHECK(g.poll()==R::ok);
            ++p.time;
            CHECK(g.poll()==R::deadline);
        }
        p.time=top-ms+1;
        CHECK(g.begin(1)==R::ok);
        p.time=top;
        CHECK(g.poll()==R::ok);
        p.time=first_tick;
        CHECK(g.poll()==R::clock_error);
        CHECK(g.begin(1)==R::ok);
        p.time=top;
        CHECK(g.poll()==R::deadline);
        p.time=-ms;
        CHECK(g.begin(100)==R::ok);
        p.time=200;
        CHECK(g.poll()==R::ok);
        --p.time;
        CHECK(g.poll()==R::clock_error);
        break;
    case 4: {
        Gate direct{rule,p,false};
        p.flag=Marker::present;
        for (int i=0;i<200;++i) {
            p.time+=11*ms;
            CHECK(direct.poll()==R::ok);
        }
        CHECK(p.clocks==200 && p.markers==0);
        CHECK(direct.cancel()==R::cancelled);
        CHECK(direct.poll()==R::cancelled && direct.cancel()==R::cancelled);
        CHECK(p.clocks==200 && p.markers==0);
        break;
    }
    case 5:
        p.time=ms-1;
        CHECK(g.begin(0)==R::ok && g.poll()==R::ok && p.markers==1);
        p.time=10*ms-1;
        CHECK(g.poll()==R::ok && p.markers==1);
        p.time=10*ms;
        CHECK(g.poll()==R::ok && p.markers==2);
        p.time=top;
        CHECK(g.poll()==R::ok && g.poll()==R::ok && p.markers==3);
        break;
    case 6:
        p.time=-ms;
        CHECK(g.begin(1)==R::ok);
        p.time=0;
        CHECK(g.poll()==R::deadline && g.cancel()==R::deadline);
        p.flag=Marker::present;
        CHECK(g.begin(1)==R::ok && g.poll()==R::cancelled);
        CHECK(g.cancel()==R::cancelled);
        p.flag=Marker::absent;
        CHECK(g.begin(1)==R::ok && g.poll()==R::ok && p.markers==3);
        break;
    case 7:
        for (auto flag:{Marker::present,Marker::failed,Marker::absent}) {
            p.time=0;
            CHECK(g.begin(1)==R::ok);
            p.time=ms;
            p.flag=flag;
            CHECK(g.poll()==(flag==Marker::failed?R::cancel_channel_error:
                              flag==Marker::present?R::cancelled:R::deadline));
        }
        CHECK(g.begin(1)==R::ok && g.poll()==R::ok);
        p.time+=ms;
        p.flag=Marker::present;
        CHECK(g.poll()==R::deadline && p.markers==4);
        break;
    case 8:
        p.bad_file=true;
        CHECK(g.poll()==R::cancel_channel_error);
        p.bad_file=false;
        p.bad_time=true;
        CHECK(g.begin(3)==R::clock_error && g.poll()==R::cancel_channel_error);
        CHECK(g.begin(0)==R::ok && g.poll()==R::clock_error);
        p.bad_time=false;
        p.flag=static_cast<Marker>(99);
        CHECK(g.begin(1)==R::ok && g.poll()==R::cancel_channel_error);
        p.flag=Marker::failed;
        CHECK(g.begin(1)==R::ok && g.poll()==R::cancel_channel_error);
        break;
    case 9:
        CHECK(g.check({})==R::ok && g.check({{},{},{},true})==R::ok);
        for (auto flag:{Marker::failed,Marker::present}) {
            p.flag=flag;
            CHECK(g.begin(20)==R::ok);
            CHECK(g.check(all)==(flag==Marker::failed?R::cancel_channel_error:R::cancelled));
        }
        CHECK(p.hosts==0 && p.devices==0);
        break;
    case 10:
        for (auto available:{19U,20U,21U}) {
            for (auto rss:{0U,1U,10U,11U}) {
                p.memory={b(available),b(rss)};
                CHECK(g.begin(0)==R::ok);
                const auto before=p.devices.load();
                const auto expected=available<20 ? R::low_host_memory :
                                    !rss || rss>10 ? R::working_set_limit : R::ok;
                CHECK(g.check(all)==expected);
                CHECK(p.devices==before+(expected==R::ok?1:0));
            }
        }
        CHECK(p.hosts==12);
        break;
    case 11:
        for (const auto free:{Count{0},Count{16},Count{17},Count{18},high}) {
            p.free=b(free);
            CHECK(g.begin(0)==R::ok);
            CHECK(g.check({{},{},b(17),false})==R::ok);
            CHECK(g.check({{},{},b(17),true})==(free<17?R::low_gpu_memory:R::ok));
        }
        CHECK(p.devices==5 && p.hosts==0);
        p.memory={b(high),b(high)};
        CHECK(g.begin(0)==R::ok && g.check({b(high),b(high),b(high),true})==R::ok);
        p.free=b(high-1);
        CHECK(g.check({b(high),b(high),b(high),true})==R::low_gpu_memory);
        break;
    case 12: {
        for (const bool host:{true,false}) {
            for (int fail:{1,2}) {
                p.fail_host=host?fail:0;
                p.fail_gpu=host?0:fail;
                CHECK(g.begin(0)==R::ok);
                const auto prior=p.devices.load();
                const auto expected=fail==1?R::allocation_failed:R::resource_check;
                CHECK(g.check(all)==expected && g.check(all)==expected && g.cancel()==expected);
                CHECK(p.devices==prior+(host?0:1));
            }
        }
        constexpr std::array names{"","deadline","cancelled","cancel_channel_error","clock_error",
                                    "request_guard_busy","invalid_limits","low_host_memory",
                                    "working_set_limit","low_gpu_memory","allocation_failed","resource_check"};
        for (std::size_t i=0;i<names.size();++i) CHECK(message(static_cast<R>(i))==names[i]);
        CHECK(message(static_cast<R>(200))=="resource_check");
        break;
    }
    case 13: {
        Pause probe;
        Gate live{rule,probe,true};
        CHECK(live.begin(3)==R::ok);
        R result=R::clock_error;
        std::jthread reader([&]{result=live.check(all);});
        probe.entered.wait();
        CHECK(live.begin(4)==R::request_guard_busy);
        probe.release.count_down();
        reader.join();
        CHECK(result==R::ok && live.begin(4)==R::ok);
        probe.time=3*ms;
        CHECK(live.poll()==R::ok);
        break;
    }
    case 14: {
        Count random=193;
        for (int i=0;i<2048;++i) {
            random=random*6364136223846793005ULL+1;
            p.time=(static_cast<Tick>(random%10000)-5000)*ms;
            const auto deadline=static_cast<int>(random%35)+1;
            CHECK(g.begin(deadline)==R::ok);
            Tick next=first_tick;
            const auto start=p.time;
            auto expected=R::ok;
            for (int j=0;j<16;++j) {
                random=random*6364136223846793005ULL+1;
                p.time+=static_cast<Tick>(random%3'000'000);
                p.flag=(random%29)==0?Marker::present:Marker::absent;
                if (expected==R::ok) {
                    const auto due=p.time/ms>=next;
                    if (due) next=p.time/ms+10;
                    if (due && p.flag==Marker::present) expected=R::cancelled;
                    else if (p.time>=start+deadline*ms) expected=R::deadline;
                }
                CHECK(g.poll()==expected);
            }
        }
        break;
    }
    case 15: {
        std::barrier ready{13};
        std::vector<std::jthread> racing;
        std::atomic<int> good{};
        for (int j=0;j<12;++j) racing.emplace_back([&]{
            ready.arrive_and_wait();
            if (g.poll()==R::ok) ++good;
        });
        ready.arrive_and_wait();
        racing.clear();
        CHECK(good==12 && p.markers==1);
        Pause probe;
        probe.flag=Marker::failed;
        Gate live{rule,probe,true};
        R result=R::ok;
        std::jthread owner([&]{result=live.poll();});
        probe.entered.wait();
        CHECK(live.cancel()==R::cancelled && live.poll()==R::cancelled);
        probe.release.count_down();
        owner.join();
        CHECK(result==R::cancelled && probe.markers==1);
        break;
    }
    case 16: {
        std::array<int,8> counts{};
        std::vector<std::jthread> sessions;
        for (std::size_t i=0;i<counts.size();++i) sessions.emplace_back([&,i]{
            Stub local;
            Gate live{rule,local,true};
            for (std::size_t k=0;k<200;++k) {
                local.time+=11*ms;
                const auto cancelled=(i+k)%2==0;
                local.flag=cancelled?Marker::present:Marker::absent;
                if (live.begin(3)==R::ok && live.check(all)==(cancelled?R::cancelled:R::ok)) ++counts[i];
            }
        });
        sessions.clear();
        for (auto count:counts) CHECK(count==200);
        CHECK(g.poll()==R::ok && p.markers==1);
        break;
    }
    default: break;
    }
}
void group(int n) {
    cases<Elapsed>(n);
    cases<Absolute>(n);
}
}
int main(int argc,char** argv) {return test::run(argc,argv,16,group);}

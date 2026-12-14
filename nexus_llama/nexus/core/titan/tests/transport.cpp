#include "nexus_next/transport.hpp"
#include "assertions.hpp"
#include <barrier>
#include <cmath>
#include <string>
#include <thread>
#include <type_traits>

namespace {
using namespace nexus::next::v1;
using namespace transport;
using A=Controller<Sorted>;
using B=Controller<Network>;
constexpr auto inf=std::numeric_limits<double>::infinity();
constexpr auto nan_value=std::numeric_limits<double>::quiet_NaN();

struct Device {
    static constexpr int version=1;
    std::uint64_t available=64U<<20U;
    double us=23;
    std::string calls;
    unsigned submitted{},reads{},fail_at{};
    void note(char c) {
        calls+=c;
        if (calls.size()==fail_at) throw std::runtime_error("worker_failure");
    }
    std::uint64_t room() {++reads;note('r');return available;}
    void sync() {note('s');}
    void bands(bool enabled) {note(enabled?'b':'d');}
    void start() {note('t');}
    void submit() {++submitted;note('x');}
    double elapsed() {note('e');return us;}
};
struct Incorrect:Sorted {static constexpr int version=2;};
struct IncorrectDevice:Device {static constexpr int version=2;};

template<class Call>
void fails(std::string_view reason,Call&& call) {
    try {call();} catch (const std::exception& e) {CHECK(reason==e.what());return;}
    CHECK(false);
}
void api() {
    static_assert(MedianV1<Sorted> && MedianV1<Network> && !MedianV1<Incorrect>);
    static_assert(StepV1<Device> && !StepV1<IncorrectDevice>);
    static_assert(!std::is_copy_constructible_v<A> && !std::is_move_constructible_v<B>);
    const A empty;
    CHECK(empty.stats()==Report{} && empty.check_pressure());
    CHECK(required_room(1)==(16U<<20U) && required_room(256)==(16U<<20U));
    CHECK(required_room(257)==(257U<<16U) && required_room(512)==(32U<<20U));
    for (auto n:{0U,513U,std::numeric_limits<unsigned>::max()})
        fails("invalid_transport_threads",[&]{(void)required_room(n);});
}

template<class T>
void round8(T& control,double dynamic,double bands) {
    for (bool expected:{false,true,true,false,false,true,true,false}) {
        auto actual=control.choose();
        CHECK(actual==expected);
        control.observe(actual?bands:dynamic);
    }
}
template<class T>
void rest(T& x,unsigned n,bool expected) {
    for (unsigned i=0;i<n;++i) {
        const auto probes=x.stats().probes;
        CHECK(x.choose()==expected);
        x.observe(nan_value);
        CHECK(x.stats().probes==probes);
    }
}
void cycle() {
    A a;
    round8(a,100,40);
    auto r=a.stats();
    CHECK(r.use_bands && !r.last && r.band_steps==4 && r.switched==4 && r.steps==8);
    CHECK(r.rounds==1 && r.changes==1 && r.probes==8 && r.next_test==72);
    CHECK(r.typical_shared_us==100 && r.typical_bands_us==40);
    CHECK(r.probe_shared_us==400 && r.probe_bands_us==160 && r.estimated_trial_tax_us==240);
}
void relearn() {
    B b;
    round8(b,100,40);
    rest(b,64,true);
    round8(b,60,120);
    const auto r=b.stats();
    CHECK(!r.use_bands && r.changes==2 && r.next_test==272 && r.probes==16 && r.rounds==2);
    rest(b,192,false);
    round8(b,100,40);
    CHECK(b.stats().use_bands && b.stats().changes==3 && b.stats().rounds==3);
}

void boundaries() {
    for (auto threshold:{90.0,98.0}) {
        for (auto at:{std::nextafter(threshold,0.0),threshold,std::nextafter(threshold,inf)}) {
            A a;
            if (threshold==98.0) {round8(a,100,40);rest(a,64,true);}
            round8(a,100,at);
            CHECK(a.stats().use_bands==(at<threshold));
        }
    }
    for (bool early:{false,true}) {
        B b;
        for (int i=0;i<8;++i) {
            const auto band=b.choose();
            b.observe(band && (early==(i<4)) ? 1 : 100);
        }
        CHECK(b.stats().typical_bands_us==50.5 && !b.stats().use_bands);
    }
}
void outliers() {
    for (auto at:{std::nextafter(130.0,0.0),130.0,std::nextafter(130.0,inf)}) {
        A a;round8(a,100,at);CHECK(a.stats().next_test==(at>130?200U:72U));
    }
    B b;
    for (auto us:{20.0,2.0,1.0,200.0,100.0,400.0,2.0,100.0}) {
        (void)b.choose(); b.observe(us);
    }
    CHECK(!b.stats().use_bands && b.stats().typical_bands_us==2 && b.stats().typical_shared_us==100);
}
void clocks() {
    for (auto invalid:{0.0,-0.0,-1.0,inf,-inf,nan_value,std::nextafter(max_duration,inf)}) {
        for (unsigned pos=0;pos<8;++pos) {
            A a;
            for (unsigned i=0;i<pos;++i) {(void)a.choose();a.observe(10);}
            (void)a.choose();
            a.observe(invalid);
            const auto r=a.stats();
            CHECK(r.steps==pos+1 && r.probes==r.steps && r.rounds==0 && !r.use_bands);
            CHECK(r.next_test==r.steps+64 && r.probe_shared_us+r.probe_bands_us==pos*10);
            rest(a,64,false);
            round8(a,100,80);
            CHECK(a.stats().use_bands);
        }
    }
}
void guarded() {
    for (unsigned pos=0;pos<=8;++pos) {
        A a;
        for (unsigned i=0;i<pos;++i) {const auto band=a.choose();a.observe(band?10:20);}
        CHECK(a.stats().use_bands==(pos==8));
        for (unsigned i=0;i<64;++i) {
            CHECK(!a.choose(i%32==0));
            a.observe(1);
            CHECK(a.stats().guarded==i+1 && !a.stats().use_bands);
        }
        const auto old=a.stats();
        round8(a,100,40);
        CHECK(a.stats().rounds==old.rounds+1 && a.stats().probes==old.probes+8);
        CHECK(a.stats().use_bands && a.stats().guarded==64);
    }
}
void order() {
    Device port;
    B c;
    for (auto calls:{"rtxse","sbtxse","txse","sdtxse","txse","sbtxse","txse","sdtxse"}) {
        port.calls.clear();
        c.run(port,1);
        CHECK(port.calls==calls);
    }
    CHECK(port.submitted==8 && port.reads==1 && c.stats().steps==8 && !c.stats().use_bands);
}
void memory() {
    for (unsigned n:{1U,257U,512U}) {
        const auto threshold=required_room(n);
        for (auto available:{threshold-1,threshold,threshold+1}) {
            Device d;
            d.available=available;
            A a;
            for (int i=0;i<65;++i) a.run(d,n);
            CHECK(a.stats().guarded==(available<threshold ? 65U:0U));
            CHECK(d.reads==3 && d.submitted==65);
        }
    }
    Device d;
    A a;
    for (auto n:{0U,513U}) fails("invalid_transport_threads",[&]{a.run(d,n);});
    CHECK(d.calls.empty() && a.stats()==Report{});
}
void failures() {
    for (auto switched:{false,true}) {
        const std::string events=switched ? "sbtxse":"rtxse";
        for (unsigned i=1;i<=events.size();++i) {
            Device d;A a;
            if (switched) {(void)a.choose();a.observe(1);}
            const auto before=a.stats();
            d.fail_at=i;
            fails("worker_failure",[&]{a.run(d,1);});
            CHECK(d.calls==events.substr(0,i) && a.stats()==before);
            CHECK(d.submitted==static_cast<unsigned>(events.find('x')<i));
            // The fake is replaced; no continuation on a possibly dirty device.
            Device fresh;
            a.run(fresh,1);
            CHECK(fresh.calls==events && a.stats().steps==before.steps+1);
        }
    }
}
void sequence() {
    B b;
    fails("transport_sequence",[&]{b.observe(10);});
    CHECK(!b.choose() && b.stats()==Report{});
    fails("transport_sequence",[&]{(void)b.choose();});
    Device d;
    fails("transport_sequence",[&]{b.run(d,1);});
    CHECK(d.calls.empty() && b.stats()==Report{});
    b.observe(42);
    fails("transport_sequence",[&]{b.observe(10);});
    CHECK(b.choose());
    b.discard();b.discard();
    CHECK(b.stats().steps==1 && b.stats().probe_shared_us==42 && b.stats().switched==0);
    CHECK(b.choose());b.observe(9);
    CHECK(b.stats().switched==1 && b.stats().band_steps==1);
}
void limits() {
    B b;
    for (std::uint32_t t=0;t<step_limit;++t) {
        const bool bands=b.choose();
        b.observe(bands ? max_duration/4:max_duration);
    }
    const auto before=b.stats();
    for (auto sum:{before.probe_shared_us,before.probe_bands_us,before.estimated_trial_tax_us,
                   before.typical_shared_us,before.typical_bands_us})
        CHECK(sum>0 && std::isfinite(sum));
    CHECK(before.steps==step_limit && before.rounds>0);
    fails("transport_step_limit",[&]{(void)b.choose();});
    Device d;
    fails("transport_step_limit",[&]{b.run(d,1);});
    CHECK(d.calls.empty() && b.stats()==before);
}
void centers() {
    constexpr Samples example{1.0,2.0,3.0,4.0};
    CHECK(Network::center(example)==2.5);
    constexpr std::array<double,6> values{0.25,1,1.5,4,50,max_duration};
    for (double i:values) for (double j:values)
        for (double k:values) for (double l:values) {
            const Samples original{i,j,k,l};
            double mid=0;
            for (unsigned a=0;a<4;++a) {
                unsigned rank=0;
                for (unsigned q=0;q<4;++q)
                    if (original[q]<original[a] || (original[q]==original[a] && q<a)) ++rank;
                if (rank==1 || rank==2) mid+=original[a]*0.5;
            }
            CHECK(Network::center(original)==mid && Sorted::center(original)==mid);
        }
}
template<class T>
bool take(T& x,std::uint32_t rand) {
    const auto mode=x.choose(x.check_pressure() && rand%5==1);
    x.observe((1u+((rand>>8U)%4000U))*0.25);
    return mode;
}
void swap() {
    A a;
    B b;
    std::uint32_t r=5;
    for (std::uint32_t i=0;i<32000;++i) {
        r=r*1664525u+1013904223u;
        CHECK(take(a,r)==take(b,r) && a.stats()==b.stats());
    }
    CHECK(a.stats().guarded>0 && a.stats().changes>0);
}

struct Throwing:decode::Recent {
    static decode::Id pick(decode::Scores) {throw std::runtime_error("bad");}
};
struct Outside:decode::Recent {
    static decode::Id pick(decode::Scores) {return 1;}
};
void graph_invalid() {
    const float example=3;
    CHECK(top_one<decode::Recent>(nullptr,1)==-1);
    for (auto width:{std::int64_t{-1},std::int64_t{0},std::int64_t{1}<<31,std::numeric_limits<std::int64_t>::max()})
        CHECK(top_one<decode::Longest>(&example,width)==-1);
    CHECK(top_one<Throwing>(&example,1)==-1);
    CHECK(top_one<Outside>(&example,1)==-1);
}
void floating() {
    constexpr auto nan=std::numeric_limits<float>::quiet_NaN();
    constexpr auto infinity=std::numeric_limits<float>::infinity();
    for (auto n:{1,4,8,16,32}) {
        std::vector<float> r(static_cast<std::size_t>(n),0.0F);
        const auto expect=[&](int at) {
            CHECK(top_one<decode::Recent>(r.data(),n)==at && top_one<decode::Longest>(r.data(),n)==at);
        };
        r.front()=-0.0F;expect(0);
        r.back()=infinity;expect(n-1);
        r.front()=nan;expect(0);
        if (n>1) {
            r.front()=-infinity;r[1]=nan;expect(n-1);
            r[1]=infinity;expect(1);
            r.back()=nan;expect(1);
        }
    }
}
void rows() {
    for (std::size_t width=1;width<=1025;++width) {
        std::vector<float> data(width+3,1e8F);
        for (std::size_t j=0;j<width;++j) data[j+3]=static_cast<float>((j*81U+width)%127U);
        const auto old=data;
        const auto expected=std::max_element(data.begin()+3,data.end())-(data.begin()+3);
        const auto n=static_cast<std::int64_t>(width);
        CHECK(top_one<decode::Recent>(data.data()+3,n)==expected);
        CHECK(top_one<decode::Longest>(data.data()+3,n)==expected);
        CHECK(old==data);
    }
}
void independent() {
    std::array<unsigned,8> counts{};
    std::barrier start(8);
    {
        std::vector<std::jthread> workers;
        for (std::size_t i=0;i<counts.size();++i) {
            workers.emplace_back([&,i]{
                A a;
                B b;
                std::array<float,8> row{};
                row[i]=1;
                start.arrive_and_wait();
                for (std::uint32_t j=1;j<=4096;++j) {
                    const auto r=(static_cast<std::uint32_t>(i)+11U)*23U+j;
                    if (take(a,r)==take(b,r) && a.stats()==b.stats() &&
                        top_one<decode::Recent>(row.data(),8)==static_cast<decode::Id>(i) &&
                        top_one<decode::Longest>(row.data(),8)==static_cast<decode::Id>(i)) ++counts[i];
                }
            });
        }
    }
    for (auto count:counts) CHECK(count==4096);
}
void group(int id) {
    constexpr std::array groups{api,cycle,relearn,boundaries,outliers,clocks,guarded,order,memory,failures,
                                sequence,limits,centers,swap,graph_invalid,floating,rows,independent};
    groups.at(static_cast<std::size_t>(id-1))();
}
}
int main(int argc,char** argv) {return test::run(argc,argv,18,group);}

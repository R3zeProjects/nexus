#include "rowlane.hpp"
#include "tests/q4/matrix_cases.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <optional>
#include <sched.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/resource.h>

namespace {
namespace num=titan::numeric::v1;
namespace wt=titan::weights::v1;
using num::Count;
using num::Word;
using Clock=std::chrono::steady_clock;

constexpr std::array names{"blk.0.attn_q.weight","blk.0.attn_k.weight",
                           "blk.0.ffn_gate.weight","blk.0.ffn_down.weight"};
constexpr Count capacity=1U<<20;
constexpr std::size_t repetitions=8;
constexpr std::size_t pairs_per_group=4;
constexpr std::size_t groups=4;

void same(std::span<const float> expected,std::span<const float> actual) {
    CHECK(expected.size()==actual.size());
    for (Count i=0;i<expected.size();++i)
        CHECK(std::bit_cast<Word>(expected[i])==std::bit_cast<Word>(actual[i]));
}
[[nodiscard]] num::Vector input_for(Count cols) {
    num::Vector in(cols);
    for (Count i=0;i<cols;++i) in[i]=float(int((171*i+31)%2053)-1026)*0x1p-11F;
    return in;
}
void store_clean(const wt::Store& store) {
    const auto s=store.stats();
    CHECK(!s.live && !s.slots && s.peak<=store.capacity());
}
double thread_ms() {
    timespec t{};
    CHECK(::clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)==0);
    return double(t.tv_sec)*1e3+double(t.tv_nsec)*1e-6;
}
struct Metric final {double wall_ms{},cpu_ms{};};
template<class Fn> Metric invoke(Fn& f,std::span<const float> expected) {
    const auto start=Clock::now();
    const auto cpu_start=thread_ms();
    const auto result=f();
    const double cpu=thread_ms()-cpu_start;
    const double wall=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    // Check *every* call, but outside either timing interval.
    CHECK(result);
    same(expected,*result);
    CHECK(wall>0 && cpu>0);
    return {wall,cpu};
}
struct Pair final {
    std::array<Metric,repetitions> a,b;
    bool a_first;
};
template<class FnA,class FnB> Pair pair(FnA& a,FnB& b,std::span<const float> expected,bool a_first) {
    Pair result{{},{},a_first};
    // One adjacent call per side, then flip; do not time eight A then eight B.
    for (std::size_t i=0;i<repetitions;++i) {
        if (a_first==(i%2==0)) {
            result.a[i]=invoke(a,expected);
            result.b[i]=invoke(b,expected);
        } else {
            result.b[i]=invoke(b,expected);
            result.a[i]=invoke(a,expected);
        }
    }
    return result;
}
void emit_calls(const std::array<Metric,repetitions>& calls) {
    std::fputc('[',stdout);
    for (std::size_t i=0;i<calls.size();++i) {
        if (i) std::fputc(',',stdout);
        std::printf("[%.8f,%.8f]",calls[i].wall_ms,calls[i].cpu_ms);
    }
    std::fputc(']',stdout);
}
void emit_pair(const char* role,const Pair& p) {
    std::printf("{\"role\":\"%s\",\"first\":\"%s\",\"a\":",role,p.a_first?"AB":"BA");
    emit_calls(p.a);
    std::fputs(",\"b\":",stdout);
    emit_calls(p.b);
    std::fputc('}',stdout);
}

struct Scheduler final {
    int cpu;
    std::optional<std::array<std::uint64_t,8>> ticks; // user,nice,sys,idle,io,irq,softirq,steal
    std::optional<std::array<std::uint64_t,3>> schedstat; // runtime ns, wait ns, slices
    long minor,major,voluntary,involuntary,rss;
};
Scheduler snapshot() {
    Scheduler v{};
    v.cpu=::sched_getcpu();
    CHECK(v.cpu>=0);
    const auto tag="cpu"+std::to_string(v.cpu);
    std::ifstream proc("/proc/stat");
    std::string line;
    while (std::getline(proc,line)) {
        if (!line.starts_with(tag+" ")) continue;
        std::istringstream parser(line);
        std::string ignored;
        parser>>ignored;
        std::array<std::uint64_t,8> ticks{};
        for (auto& i:ticks) parser>>i;
        if (parser) v.ticks=ticks;
        break;
    }
    std::ifstream sched("/proc/thread-self/schedstat");
    std::array<std::uint64_t,3> schedstat{};
    for (auto& i:schedstat) sched>>i;
    if (sched) v.schedstat=schedstat;
    rusage data{};
    CHECK(::getrusage(RUSAGE_THREAD,&data)==0);
    v.minor=data.ru_minflt;
    v.major=data.ru_majflt;
    v.voluntary=data.ru_nvcsw;
    v.involuntary=data.ru_nivcsw;
    v.rss=data.ru_maxrss;
    return v;
}
template<std::size_t N> void counter(const std::optional<std::array<std::uint64_t,N>>& opt) {
    if (!opt) {
        std::fputs("null",stdout);
        return;
    }
    std::fputc('[',stdout);
    for (std::size_t i=0;i<N;++i) {
        if (i) std::fputc(',',stdout);
        std::printf("%" PRIu64,(*opt)[i]);
    }
    std::fputc(']',stdout);
}
void emit_scheduler(const Scheduler& s) {
    std::printf("{\"cpu\":%d,\"minor_faults\":%ld,\"major_faults\":%ld,"
       "\"voluntary_cs\":%ld,\"involuntary_cs\":%ld,\"shared_peak_rss_kib\":%ld,"
       "\"cpu_ticks\":",s.cpu,s.minor,s.major,s.voluntary,s.involuntary,s.rss);
    counter(s.ticks);
    std::fputs(",\"thread_schedstat\":",stdout);
    counter(s.schedstat);
    std::fputc('}',stdout);
}

void measure(const wt::Store& store,const char* name,std::size_t shape,bool screen) {
    const auto* tensor=store.catalog()->tensor(name);
    CHECK(tensor && tensor->rank==2 && tensor->code==2);
    const Count cols=tensor->extent[0],rows=tensor->extent[1];
    const auto x=input_for(cols);
    auto a=[&]{return num::matvec(store,name,x);};
    auto b=[&]{return rowlane::matvec(store,name,x);};
    const auto expected=a();
    CHECK(expected && expected->size()==rows);
    // Warm up stock on the selected shape in both modes. Screening never invokes B.
    for (int i=0;i<2;++i) {
        const auto warm=a();
        CHECK(warm);
        same(*expected,*warm);
    }
    rowlane::Trace trace{};
    if (!screen) {
        const auto trial=rowlane::matvec(store,name,x,{}, {}, {},&trace);
        CHECK(trial && trace.lane_eligible && trace.simd_rows);
        same(*expected,*trial);
        CHECK(trace.scratch_high<=128 && !trace.replayed_tiles);
        const Count n=rows*cols/32;
        CHECK(trace.window_requests==(n+capacity/18-1)/(capacity/18));
        CHECK(trace.simd_rows*cols/32+trace.scalar_blocks==n);
    }
    store_clean(store);
    const Count held_peak=store.stats().peak;
    const auto before=snapshot();
    Pair screened{};
    std::array<Pair,7> aa{};
    std::array<Pair,groups*pairs_per_group> ab{};
    if (screen) {
        screened=pair(a,a,*expected,shape%2==0);
    } else {
        aa[0]=pair(a,a,*expected,true);
        aa[1]=pair(a,a,*expected,false);
        for (std::size_t g=0;g<groups;++g) {
            for (std::size_t p=0;p<pairs_per_group;++p) {
                const bool first_a=((p==0 || p==3)==((shape+g)%2==0));
                ab[g*pairs_per_group+p]=pair(a,b,*expected,first_a);
                store_clean(store);
            }
            if (g+1<groups) aa[2+g]=pair(a,a,*expected,g%2==0);
        }
        aa[5]=pair(a,a,*expected,true);
        aa[6]=pair(a,a,*expected,false);
    }
    const auto after=snapshot();
    CHECK(before.cpu==after.cpu);
    store_clean(store);
    CHECK(store.stats().peak==held_peak);
    std::printf("{\"event\":\"%s\",\"tensor\":\"%s\",\"columns\":%" PRIu64
        ",\"rows\":%" PRIu64 ",\"verified_words_per_call\":%" PRIu64
        ",\"simd_rows\":%" PRIu64 ",\"scalar_blocks\":%" PRIu64
        ",\"window_requests\":%" PRIu64 ",\"packed_scratch_high\":%" PRIu64
        ",\"store_limit\":%" PRIu64 ",\"store_held_peak\":%" PRIu64 ",\"before\":",
        screen?"screen":"confirm",name,cols,rows,rows,trace.simd_rows,trace.scalar_blocks,
        trace.window_requests,trace.scratch_high,store.capacity(),held_peak);
    emit_scheduler(before);
    std::fputs(",\"after\":",stdout);
    emit_scheduler(after);
    std::fputs(",\"pairs\":[",stdout);
    if (screen) emit_pair("screen",screened);
    else {
        emit_pair("before",aa[0]);
        std::fputc(',',stdout);
        emit_pair("before",aa[1]);
        for (std::size_t g=0;g<groups;++g) {
            for (std::size_t p=0;p<pairs_per_group;++p) {
                std::fputc(',',stdout);
                emit_pair("AB",ab[g*pairs_per_group+p]);
            }
            if (g+1<groups) {
                std::fputc(',',stdout);
                emit_pair("between",aa[2+g]);
            }
        }
        std::fputc(',',stdout);
        emit_pair("after",aa[5]);
        std::fputc(',',stdout);
        emit_pair("after",aa[6]);
    }
    std::puts("]}");
}
} // namespace

int main(int argc,char** argv) {
    CHECK(argc==3);
    CHECK(std::setvbuf(stdout,nullptr,_IOLBF,0)==0);
    const std::string_view mode(argv[1]);
    CHECK((mode=="--screen" || mode=="--confirm") && rowlane::sse2_available());
    const auto store=wt::Store::open(argv[2],{capacity,1});
    CHECK(store && store->catalog()->profile().architecture=="qwen2");
    for (std::size_t i=0;i<names.size();++i) measure(*store,names[i],i,mode=="--screen");
}

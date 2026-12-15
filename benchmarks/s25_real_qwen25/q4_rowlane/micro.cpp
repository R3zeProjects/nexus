#include "rowlane.hpp"
#include "tests/q4/matrix_cases.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <ctime>
#include <limits>
#include <memory_resource>
#include <optional>
#include <random>
#include <string_view>
#include <utility>
#include <xmmintrin.h>

namespace {
namespace num=titan::numeric::v1;
namespace q4=num::q4;
namespace cc=titan::catalog::v1;
namespace wt=titan::weights::v1;
using E=num::Error;
using F=num::Vector;
using num::Count;
using num::Word;
using TestPattern=q4test::Pattern<2>::Both;
using Clock=std::chrono::steady_clock;
constexpr std::size_t trials=16,repeats=4;
constexpr Count real_window=1U<<20;
constexpr std::array names{"blk.0.attn_q.weight","blk.0.attn_k.weight",
                           "blk.0.ffn_gate.weight","blk.0.ffn_down.weight"};
constexpr rowlane::Policy scalar{rowlane::Route::scalar};

Count words(std::span<const float> a,std::span<const float> b) {
    CHECK(a.size()==b.size());
    for (Count i=0;i<a.size();++i)
        CHECK(std::bit_cast<Word>(a[i])==std::bit_cast<Word>(b[i]));
    return a.size();
}
void same_failure(const num::Result<F>& a,const num::Result<F>& b,E code) {
    CHECK(!a && !b && a.error().code==code && b.error().code==code);
    CHECK(a.error().storage.code==b.error().storage.code &&
          a.error().storage.cause==b.error().storage.cause &&
          a.error().storage.offset==b.error().storage.offset);
}
void free(const wt::Store& s) {
    CHECK(!s.stats().live && !s.stats().slots && s.stats().peak<=s.capacity());
}
F input_for(Count cols) {
    F in(cols);
    for (Count i=0;i<cols;++i) {
        const auto sign=int((171*i+31)%2053)-1026;
        in[i]=float(sign)*0x1p-11F;
    }
    return in;
}
sample::Bytes fixture(Count columns,Count rows,const sample::Bytes& packed) {
    sample::Writer w;
    w.head();
    w.text("w");
    w.put(Word{2}); w.put(columns); w.put(rows); w.put(Word{2}); w.put(Count{0});
    w.align();
    w.raw.insert(w.raw.end(),packed.begin(),packed.end());
    return std::move(w.raw);
}
class ResetFE final {
    std::fenv_t saved_{};
    unsigned mxcsr_=_mm_getcsr();
public:
    ResetFE() {CHECK(std::fegetenv(&saved_)==0 && num::environment_ok());}
    ~ResetFE() {CHECK(std::fesetenv(&saved_)==0); _mm_setcsr(mxcsr_);}
};

enum class Change { none, fe_down, ftz, daz, cancel_and_down, fault_and_down };
enum class Hook { read, after_verify, allocate, deallocate };
struct Scenario final { Hook hook; Change change; std::size_t at; E code; };
struct Action final {
    Change which=Change::none;
    std::stop_source* stop=nullptr;
    bool fired=false;
    void change() noexcept {
        fired=true;
        switch (which) {
        case Change::none: break;
        case Change::ftz: _mm_setcsr(_mm_getcsr()|0x8000U); break;
        case Change::daz: _mm_setcsr(_mm_getcsr()|0x0040U); break;
        case Change::cancel_and_down:
            stop->request_stop();
            [[fallthrough]];
        case Change::fe_down:
        case Change::fault_and_down: CHECK(std::fesetround(FE_DOWNWARD)==0); break;
        }
    }
};
struct Op final {
    Count at,size;
    bool verify;
    bool operator==(const Op&) const =default;
};
struct Tape final {
    std::array<Op,4096> entries{};
    std::size_t count{};
    void add(Op op) noexcept {
        CHECK(count<entries.size());
        entries[count++]=op;
    }
    [[nodiscard]] std::span<const Op> view() const noexcept {return std::span(entries).first(count);}
};
class Source final : public cc::SourceV1 {
    sample::Bytes bytes_;
    std::size_t reads_{};
    mutable bool after_=false;
public:
    const Scenario config;
    Action& fx;
    bool armed=false;
    mutable Tape tape;
    Source(sample::Bytes bytes,Scenario s,Action& effect)
        : bytes_(std::move(bytes)),config(s),fx(effect) {}
    Count extent() const noexcept override {return bytes_.size();}
    cc::Error verify() const noexcept override {
        if (armed) tape.add({0,0,true});
        if (armed && after_) {
            after_=false;
            fx.change();
        }
        return cc::Error::ok;
    }
    cc::Error read(Count start, std::span<std::byte> out) noexcept override {
        if (armed) tape.add({start,out.size(),false});
        if (armed && ++reads_==config.at) {
            if (config.hook==Hook::after_verify) after_=true;
            if (config.hook==Hook::read) {
                fx.change();
                if (config.change==Change::fault_and_down) return cc::Error::short_read;
            }
        }
        return cc::Memory(bytes_).read(start,out);
    }
};
class Resource final : public std::pmr::memory_resource {
    const Scenario config_;
    Action& fx_;
    std::size_t allocated_{},released_{};
    void* do_allocate(std::size_t n,std::size_t a) override {
        auto* p=std::pmr::new_delete_resource()->allocate(n,a);
        if (config_.hook==Hook::allocate && ++allocated_==config_.at) fx_.change();
        return p;
    }
    void do_deallocate(void* p,std::size_t n,std::size_t a) override {
        std::pmr::new_delete_resource()->deallocate(p,n,a);
        if (config_.hook==Hook::deallocate && ++released_==config_.at) fx_.change();
    }
    bool do_is_equal(const std::pmr::memory_resource& r) const noexcept override {return this==&r;}
public:
    Resource(Scenario s,Action& effect) : config_(s),fx_(effect) {}
};
struct Observation final {
    num::Result<F> reply;
    Tape tape;
    rowlane::Trace trace;
    unsigned flags;
};

Observation observed(const sample::Bytes& gguf,std::span<const float> x,Count cap,
    bool candidate,rowlane::Policy policy={},std::optional<Scenario> scenario=std::nullopt,
    num::Options opt={},bool live=false) {
    const ResetFE reset;
    std::stop_source stop;
    const auto sc=scenario.value_or(Scenario{Hook::read,Change::none,0,E::internal_error});
    Action fx{sc.change,&stop};
    auto source=std::make_shared<Source>(gguf,sc,fx);
    auto alloc=std::make_shared<Resource>(sc,fx);
    auto s=wt::Store::attach(source,{cap,1,{},alloc});
    CHECK(s);
    source->armed=true;
    const auto token=(live || sc.change==Change::cancel_and_down) ? stop.get_token() : std::stop_token{};
    rowlane::Trace trace{};
    auto reply=candidate ? rowlane::matvec(*s,"w",x,policy,opt,token,&trace)
                        : num::matvec(*s,"w",x,opt,token);
    CHECK(!scenario || (fx.fired && !num::environment_ok()));
    const unsigned flags=_mm_getcsr();
    free(*s);
    return {std::move(reply),source->tape,trace,flags};
}
void same_tape(const Observation& a,const Observation& b) {
    CHECK(std::ranges::equal(a.tape.view(),b.tape.view()));
    // Verify alignment-independent Source replay and SSE status flags, not just output.
    CHECK(a.flags==b.flags);
}

struct Coverage final {Count words{},simd_rows{},scalar_blocks{},replays{},storage{},callbacks{},errors{};};
Coverage synthetic() {
    Coverage counts{};
    CHECK(rowlane::packed_tile_bytes()<=sizeof(q4::Block) && rowlane::packed_tile_bytes()<=128);
    for (Count cols:{32U,96U,224U,320U}) {
        constexpr Count rows=13;
        const Count blocks=rows*cols/q4::values;
        const TestPattern data(blocks);
        auto x=input_for(cols);
        x[0]=-0.F;
        x[1]=std::numeric_limits<float>::denorm_min();
        x[2]=0x1p90F;
        const auto doc=fixture(cols,rows,data.packed);
        const auto row_bytes=cols/q4::values*q4::bytes;
        const std::array<Count,8> caps{18U,19U,35U,53U,127U,4*row_bytes,5*row_bytes+18,8192U};
        for (auto cap:caps) {
            const auto a=observed(doc,x,cap,false);
            const auto b=observed(doc,x,cap,true);
            CHECK(a.reply && b.reply);
            same_tape(a,b);
            ++counts.storage;
            counts.words+=words(*a.reply,*b.reply);
            counts.simd_rows+=b.trace.simd_rows;
            counts.scalar_blocks+=b.trace.scalar_blocks;
            CHECK(b.trace.scratch_high<=128 && b.trace.window_requests==(blocks+cap/18-1)/(cap/18));
            if (cap>=4*row_bytes && rowlane::sse2_available()) CHECK(b.trace.simd_rows);
            if (cap<4*row_bytes) CHECK(!b.trace.simd_rows);
        }
    }
    const auto gguf=fixture(64,8,TestPattern(16).packed);
    auto x=input_for(64);
    constexpr Count cap=4*2*q4::bytes;
    const auto reference=observed(gguf,x,cap,false);
    CHECK(reference.reply);
    for (int guard=0;guard<4;++guard) {
        rowlane::Policy p{};
        num::Options o{};
        if (guard==0) p.permit_sse2=false;
        if (guard==1) o.nibbles=q4::Method::linear;
        if (guard==2) o.reduce=num::fused;
        const auto a=observed(gguf,x,cap,false,p,std::nullopt,o,guard==3);
        const auto b=observed(gguf,x,cap,true,p,std::nullopt,o,guard==3);
        CHECK(a.reply && b.reply && !b.trace.lane_eligible && !b.trace.simd_rows);
        same_tape(a,b);
        ++counts.storage;
        counts.words+=words(*a.reply,*b.reply);
    }

    // A later lane's malformed scale must not preempt the first row's overflow.
    TestPattern two_errors(16);
    two_errors.packed[6*q4::bytes+1]=std::byte{0x7c}; // row 3, first block
    auto bad=fixture(64,8,two_errors.packed);
    F big(64);
    big[0]=std::numeric_limits<float>::max();
    {
        const auto a=observed(bad,big,cap,false);
        const auto b=observed(bad,big,cap,true);
        same_failure(a.reply,b.reply,E::output_overflow);
        same_tape(a,b);
        CHECK(!rowlane::sse2_available() || b.trace.replayed_tiles==1);
        ++counts.errors;
        ++counts.storage;
        counts.replays+=b.trace.replayed_tiles;
    }
    // A later invalid tile cannot publish an earlier successful vector group.
    TestPattern late(16);
    late.packed[14*q4::bytes+1]=std::byte{0x7c};
    bad=fixture(64,8,late.packed);
    {
        const auto a=observed(bad,x,cap,false);
        const auto b=observed(bad,x,cap,true);
        same_failure(a.reply,b.reply,E::nonfinite_weight);
        same_tape(a,b);
        CHECK(!rowlane::sse2_available() || (b.trace.replayed_tiles==1 && b.trace.simd_rows==4));
        ++counts.errors;
        ++counts.storage;
        counts.replays+=b.trace.replayed_tiles;
    }

    constexpr std::array callbacks{
        Scenario{Hook::read,Change::fe_down,2,E::floating_environment},
        Scenario{Hook::read,Change::ftz,2,E::floating_environment},
        Scenario{Hook::after_verify,Change::daz,2,E::floating_environment},
        Scenario{Hook::allocate,Change::ftz,2,E::floating_environment},
        Scenario{Hook::deallocate,Change::fe_down,1,E::floating_environment},
        Scenario{Hook::read,Change::cancel_and_down,2,E::cancelled},
        Scenario{Hook::allocate,Change::cancel_and_down,2,E::cancelled},
        Scenario{Hook::deallocate,Change::cancel_and_down,2,E::cancelled},
        Scenario{Hook::read,Change::fault_and_down,2,E::storage},
    };
    for (Scenario sc:callbacks) {
        const auto a=observed(gguf,x,cap,false,{},sc);
        const auto b=observed(gguf,x,cap,true,{},sc);
        same_failure(a.reply,b.reply,sc.code);
        same_tape(a,b);
        if (sc.change==Change::cancel_and_down) CHECK(!b.trace.lane_eligible);
        ++counts.callbacks;
        ++counts.storage;
        counts.replays+=b.trace.replayed_tiles;
    }
    auto s=sample::open(sample::matrix(2,{64,8},TestPattern(16).packed),cap);
    auto small=sample::open(sample::matrix(2,{64,8},TestPattern(16).packed),17);
    const auto both=[&](const wt::Store& store,num::View name,std::span<const float> input,E err,
                        num::Options opt={},std::stop_token stop={}) {
        same_failure(num::matvec(store,name,input,opt,stop),rowlane::matvec(store,name,input,{},opt,stop),err);
        ++counts.errors;
    };
    both(wt::Store{},"w",x,E::store_closed);
    both(s,"absent",x,E::unknown_tensor);
    both(s,"w",std::span<const float>(x).first(63),E::invalid_shape);
    both(s,"w",x,E::dimension_limit,{63});
    both(s,"w",x,E::invalid_limits,{0});
    both(s,"w",x,E::invalid_limits,{num::max_values,nullptr});
    both(s,"w",x,E::invalid_limits,{num::max_values,num::ordered,{},static_cast<q4::Method>(99)});
    both(small,"w",x,E::window_too_small);
    x.back()=std::bit_cast<float>(Word{0x7f800001});
    both(s,"w",x,E::nonfinite_input);
    x=input_for(64);
    std::stop_source stopped;
    stopped.request_stop();
    both(s,"w",x,E::cancelled,{},stopped.get_token());
    {
        const ResetFE reset;
        CHECK(std::fesetround(FE_UPWARD)==0);
        both(s,"w",x,E::floating_environment);
        CHECK(std::fegetround()==FE_UPWARD);
    }
    const Scenario no_fault{Hook::read,Change::none,0,E::internal_error};
    Action no_change{};
    auto tracked=std::make_shared<Source>(gguf,no_fault,no_change);
    auto limited=wt::Store::attach(tracked,{cap,1});
    CHECK(limited);
    tracked->armed=true;
    {
        const auto held=limited->read("w",{0,1});
        CHECK(held);
        const auto seen=tracked->tape.count;
        both(*limited,"w",x,E::storage);
        CHECK(tracked->tape.count==seen && limited->stats().live==1 && limited->stats().slots==1);
        ++counts.storage;
    }
    free(*limited);
    return counts;
}

void emit_qa(const Coverage& counts) {
    std::printf("{\"event\":\"functional\",\"exact_words\":%" PRIu64
        ",\"vector_rows_synthetic\":%" PRIu64 ",\"scalar_blocks_synthetic\":%" PRIu64
        ",\"replayed_tiles\":%" PRIu64 ",\"store_trace_pairs\":%" PRIu64
        ",\"callback_checks\":%" PRIu64 ",\"other_errors\":%" PRIu64
        ",\"packed_tile_bytes\":%" PRIu64 ",\"sse2_available\":%s}\n",
        counts.words,counts.simd_rows,counts.scalar_blocks,counts.replays,counts.storage,
        counts.callbacks,counts.errors,rowlane::packed_tile_bytes(),rowlane::sse2_available()?"true":"false");
}

struct Times final {double wall_ms,cpu_ms;};
double thread_cpu_ms() {
    timespec t{};
    CHECK(::clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)==0);
    return double(t.tv_sec)*1e3+double(t.tv_nsec)*1e-6;
}
template<class Fn> Times timed(Fn&& f,std::span<const float> expected) {
    num::Result<F> result;
    const auto wall=Clock::now();
    const auto cpu=thread_cpu_ms();
    for (std::size_t i=0;i<repeats;++i) {
        result=f();
        CHECK(result);
    }
    const auto used=thread_cpu_ms()-cpu;
    const auto elapsed=std::chrono::duration<double,std::milli>(Clock::now()-wall).count();
    CHECK(words(expected,*result)==expected.size());
    return {elapsed/repeats,used/repeats};
}
void emit_time(Times t) {
    std::printf("{\"wall_ms\":%.8f,\"cpu_ms\":%.8f}",t.wall_ms,t.cpu_ms);
}
struct Pair final { Times a,b; bool a_first; };
void emit_pair(Pair q) {
    std::printf("{\"order\":\"%s\",\"a\":",q.a_first?"AB":"BA");
    emit_time(q.a);
    std::fputs(",\"b\":",stdout);
    emit_time(q.b);
    std::fputc('}',stdout);
}
template<class T,class Emit> void vector_json(const char* key,const T& list,Emit emit) {
    std::printf(",\"%s\":[",key);
    for (std::size_t i=0;i<list.size();++i) {
        if (i) std::fputc(',',stdout);
        emit(list[i]);
    }
    std::fputc(']',stdout);
}

void measure(const wt::Store& store,const char* name,std::size_t case_id,bool time_it) {
    const auto* tensor=store.catalog()->tensor(name);
    CHECK(tensor && tensor->rank==2 && tensor->code==2);
    const Count cols=tensor->extent[0],rows=tensor->extent[1];
    const auto x=input_for(cols);
    const auto a=[&]{return num::matvec(store,name,x);};
    const auto b=[&]{return rowlane::matvec(store,name,x);};
    const auto s=[&]{return rowlane::matvec(store,name,x,scalar);};
    const auto expected=a();
    const auto scalar_check=s();
    rowlane::Trace trace{};
    const auto trial=rowlane::matvec(store,name,x,{}, {}, {},&trace);
    CHECK(expected && scalar_check && trial && trace.lane_eligible && trace.simd_rows);
    CHECK(words(*expected,*scalar_check)==rows && words(*expected,*trial)==rows);
    CHECK(trace.scratch_high<=128 && !trace.replayed_tiles);
    constexpr Count unit=18;
    const Count n=rows*cols/32;
    CHECK(trace.window_requests==(n+real_window/unit-1)/(real_window/unit));
    CHECK(trace.simd_rows*cols/32+trace.scalar_blocks==n);
    free(store);
    if (!time_it) {
        std::printf("{\"event\":\"ready\",\"tensor\":\"%s\",\"columns\":%" PRIu64
            ",\"rows\":%" PRIu64 ",\"simd_rows\":%" PRIu64 ",\"window_requests\":%" PRIu64
            ",\"packed_scratch_high\":%" PRIu64 "}\n",
            name,cols,rows,trace.simd_rows,trace.window_requests,trace.scratch_high);
        return;
    }

    std::array<bool,trials> orders{};
    std::fill_n(orders.begin(),trials/2,true);
    auto random=std::mt19937(771927U+static_cast<unsigned>(case_id));
    std::ranges::shuffle(orders,random);
    std::array<Pair,2> noise_pre{},noise_post{};
    std::array<Times,4> diag{};
    std::array<Pair,trials> paired{};
    for (auto& pair:noise_pre) {
        pair={timed(a,*expected),timed(a,*expected),true};
    }
    diag[0]=timed(s,*expected);
    diag[1]=timed(s,*expected);
    for (std::size_t i=0;i<trials;++i) {
        const bool first=orders[i];
        if (first) paired[i]={timed(a,*expected),timed(b,*expected),true};
        else {
            const auto b_time=timed(b,*expected);
            const auto a_time=timed(a,*expected);
            paired[i]={a_time,b_time,false};
        }
        free(store);
    }
    diag[2]=timed(s,*expected);
    diag[3]=timed(s,*expected);
    for (auto& pair:noise_post) {
        pair={timed(a,*expected),timed(a,*expected),true};
    }

    std::printf("{\"event\":\"shape\",\"tensor\":\"%s\",\"columns\":%" PRIu64
        ",\"rows\":%" PRIu64 ",\"expected_row_words\":%" PRIu64 ",\"window_requests\":%" PRIu64
        ",\"simd_rows\":%" PRIu64 ",\"scalar_blocks\":%" PRIu64 ",\"packed_scratch_high\":%" PRIu64,
        name,cols,rows,rows,trace.window_requests,trace.simd_rows,trace.scalar_blocks,trace.scratch_high);
    vector_json("aa_before",noise_pre,emit_pair);
    vector_json("paired",paired,emit_pair);
    vector_json("aa_after",noise_post,emit_pair);
    vector_json("private_scalar",diag,emit_time);
    std::puts("}");
}
} // namespace

int main(int argc,char** argv) {
    CHECK(argc==2 || argc==3);
    const auto qa=synthetic();
    emit_qa(qa);
    if (argc==2) {
        CHECK(std::string_view(argv[1])=="--synthetic");
        return 0;
    }
    const std::string_view mode(argv[1]);
    CHECK((mode=="--run-micro" || mode=="--verify-real") && rowlane::sse2_available());
    const auto store=wt::Store::open(argv[2],{real_window,1});
    CHECK(store && store->catalog()->profile().architecture=="qwen2");
    for (std::size_t i=0;i<names.size();++i) measure(*store,names[i],i,mode=="--run-micro");
}

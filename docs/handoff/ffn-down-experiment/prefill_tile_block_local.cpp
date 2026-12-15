// Scratch-only .57 experiment: exact individual down-projection versus a prefix-position tile.
// Do not install or add this file to Nexus. The numeric/weight archives and model remain unmodified.
#include "qcpu_detail.hpp"
#include "titan/q4.hpp"
#include "titan/qwen2_chat.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <time.h>

namespace n = titan::numeric::v1;
namespace q = titan::qcpu::v1;
namespace d = titan::qcpu::v1::detail;
namespace b = titan::qwen2::v1;
namespace w = titan::weights::v1;

using U = n::Count;
using E = n::Error;
using F = std::span<const float>;

constexpr std::array<q::Word,3> layers{0,11,23};
constexpr U inputs=21, cols=4864, rows=896, tile_max=8, window=U{1}<<20;
constexpr U weight_bytes=rows*cols/n::q4::values*n::q4::bytes;
constexpr U input_values=layers.size()*inputs*cols;
constexpr U block_values=layers.size()*inputs*rows;
constexpr U capture_values=input_values+2*block_values;
static_assert(inputs*rows*sizeof(float)<(U{1}<<17));
static_assert(sizeof(float)==sizeof(std::uint32_t));
static_assert((cols % n::q4::values)==0);

void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
bool finite_bits(float x) { return (std::bit_cast<std::uint32_t>(x)&0x7f800000U)!=0x7f800000U; }
auto reject(E err) { return std::unexpected(n::Failure{err}); }

unsigned layer_slot(unsigned layer) {
    const auto at=std::find(layers.begin(),layers.end(),layer);
    require(at!=layers.end(),"not a pinned layer");
    return static_cast<unsigned>(at-layers.begin());
}
std::string weight(const unsigned layer) {
    (void)layer_slot(layer);
    return "blk."+std::to_string(layer)+".ffn_down.weight";
}
const w::input::Descriptor* pinned(const w::Store& s,std::string_view name) {
    const auto* c=s.catalog();
    if (!c || c->profile().architecture!="qwen2") return nullptr;
    return c->tensor(name);
}

struct Result {
    n::Vector data;
    U logical_bytes{}, blocks{}, windows{}, max_lease{};
};
using Reply = n::Result<Result>;

Reply reference(const w::Store& s,std::string_view name,F values,U p,n::Options opts,
                std::stop_token stop) {
    require(p>=1 && p<=inputs && p*cols==values.size(),"bad reference input count");
    Result out{n::Vector(p*rows)};
    for (U j=0;j<p;++j) {
        auto y=n::matvec(s,name,values.subspan(j*cols,cols),opts,stop);
        if (!y) return std::unexpected(y.error());
        require(y->size()==rows,"bad reference output shape");
        std::copy(y->begin(),y->end(),out.data.begin()+j*rows);
    }
    const U capacity=(s.capacity()/n::q4::bytes)*n::q4::bytes;
    // Derived, not syscall/OS counters; .57 Store reads exactly this shape/stride.
    out.logical_bytes=p*weight_bytes;
    out.blocks=out.logical_bytes/n::q4::bytes;
    out.windows=p*((weight_bytes+capacity-1)/capacity);
    out.max_lease=std::min(capacity,weight_bytes);
    return out;
}

// Adapter control: each lane keeps the same ordered reducer and finite checks.
// Separate the 32-value dot from the outer lane/window loop so its live state
// is not spilled and reloaded around every call to the existing reducer.
[[gnu::noipa]] bool block_local_sum(double& sum,const n::q4::Block& weights,const float* x,
                                   n::ReductionV1 reduce) noexcept {
    double acc=sum;
    for (U j=0;j<weights.size();++j) {
        acc=reduce(acc,weights[j],x[j]);
        if (!std::isfinite(acc)) return false;
    }
    sum=acc;
    return true;
}

// Scalar-order only: use the same validated decoder, FP policy and reducer as the released
// code. The only potential saving is one Store window and exact decode per group of inputs.
// An optional test hook requests a stop after the first window (never present in timing).
[[gnu::noipa]] Reply tiled(const w::Store& s,std::string_view name,F values,U p,U width,
                           n::Options opts,std::stop_token stop,std::stop_source* test_stop=nullptr) {
    if (stop.stop_requested()) return reject(E::cancelled);
    if (!n::environment_ok()) return reject(E::floating_environment);
    if (!opts.reduce || opts.reduce!=n::ordered || opts.nibbles!=n::q4::Method::paired ||
        !p || p>inputs || !std::has_single_bit(width) || width>tile_max)
        return reject(E::invalid_limits);
    if (!s.catalog()) return reject(E::store_closed);
    const auto* spec=pinned(s,name);
    if (!spec) return reject(E::unknown_tensor);
    if (spec->rank!=2 || spec->extent[0]!=cols || spec->extent[1]!=rows ||
        spec->code!=2 || spec->bytes!=weight_bytes || values.size()!=p*cols ||
        cols>opts.limit || rows>opts.limit)
        return reject(E::invalid_shape);
    const U chunk=s.capacity()/n::q4::bytes;
    if (!chunk) return reject(E::window_too_small);
    if (!std::ranges::all_of(values,finite_bits)) return reject(E::nonfinite_input);
    try {
        Result out{n::Vector(p*rows)};
        for (U offset=0;offset<p;offset+=width) {
            const U count=std::min(width,p-offset);
            U column=0,out_row=0;
            std::array<double,tile_max> sum{};
            constexpr U units=weight_bytes/n::q4::bytes;
            for (U at=0;at<units;) {
                const U blocks=std::min(chunk,units-at);
                const U length=blocks*n::q4::bytes;
                {
                    const auto lease=s.read(name,{at*n::q4::bytes,length},stop);
                    if (!lease) {
                        if (lease.error().code==w::Error::cancelled) return reject(E::cancelled);
                        return std::unexpected(n::Failure{E::storage,lease.error()});
                    }
                    const auto data=lease->bytes();
                    for (U i=0;i<blocks;++i) {
                        if (!(i%1024) && stop.stop_requested()) return reject(E::cancelled);
                        const auto decoded=n::q4::decode(data.subspan(i*n::q4::bytes,n::q4::bytes),opts.nibbles,stop);
                        if (!decoded) return std::unexpected(decoded.error());
                        for (U lane=0;lane<count;++lane) {
                            const auto* activation=values.data()+(offset+lane)*cols+column;
                            if (!block_local_sum(sum[lane],*decoded,activation,opts.reduce))
                                return reject(E::nonfinite_accumulator);
                        }
                        column+=decoded->size();
                        if (column==cols) {
                            for (U lane=0;lane<count;++lane) {
                                if (std::abs(sum[lane])>std::numeric_limits<float>::max())
                                    return reject(E::output_overflow);
                                out.data[(offset+lane)*rows+out_row]=static_cast<float>(sum[lane]);
                                sum[lane]=0;
                            }
                            column=0;
                            ++out_row;
                        }
                    }
                }
                at+=blocks;
                ++out.windows;
                out.logical_bytes+=length;
                out.blocks+=blocks;
                out.max_lease=std::max(out.max_lease,length);
                if (test_stop) test_stop->request_stop();
            }
            if (column!=0 || out_row!=rows) return reject(E::invalid_shape);
        }
        if (stop.stop_requested()) return reject(E::cancelled);
        return out;
    } catch (const std::bad_alloc&) {
        return reject(E::allocation_failed);
    } catch (...) {
        return reject(E::internal_error);
    }
}

bool same(F a,F c) {
    return a.size()==c.size() && std::equal(a.begin(),a.end(),c.begin(),[](float aa,float cc) {
        return std::bit_cast<std::uint32_t>(aa)==std::bit_cast<std::uint32_t>(cc);
    });
}
std::uint64_t digest(F a) {
    std::uint64_t h=14695981039346656037ull;
    for (float val:a) {h^=std::bit_cast<std::uint32_t>(val);h*=1099511628211ull;}
    return h;
}
void save(const char* path,F data) {
    std::ofstream out(path,std::ios::binary|std::ios::out|std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()),static_cast<std::streamsize>(data.size_bytes()));
    require(out.good(),"could not write scratch evidence");
}
n::Vector load(const char* path,U count) {
    n::Vector out(count);
    std::ifstream in(path,std::ios::binary);
    in.read(reinterpret_cast<char*>(out.data()),out.size()*sizeof(float));
    require(in.good() && in.peek()==std::char_traits<char>::eof(),"wrong activation file size");
    require(std::ranges::all_of(out,finite_bits),"invalid capture");
    return out;
}

struct Capture final : d::Observer {
    n::Vector positions=n::Vector(capture_values);
    std::array<float,cols> gate{};
    std::array<unsigned char,layers.size()*inputs> visits{};
    std::array<unsigned char,layers.size()*inputs> residual_before{},residual_after{};
    q::Word previous_layer=0,previous_position=0;
    bool ready=false;
    void state(d::State e) override {
        const auto choice=std::find(layers.begin(),layers.end(),e.layer);
        if (choice==layers.end() || (e.site!=d::Site::ffn_gate && e.site!=d::Site::ffn_up &&
                                     e.site!=d::Site::attention_residual && e.site!=d::Site::block_output))
            return;
        require(e.position<inputs,"unexpected trace position");
        const auto index=(choice-layers.begin())*inputs+e.position;
        if (e.site==d::Site::attention_residual || e.site==d::Site::block_output) {
            const bool after=e.site==d::Site::block_output;
            require(e.values.size()==rows,"unexpected residual width");
            auto& counters=after ? residual_after : residual_before;
            require(!counters[index],"duplicate residual trace");
            auto* dst=positions.data()+input_values+(after ? block_values : 0U)+index*rows;
            std::copy(e.values.begin(),e.values.end(),dst);
            ++counters[index];
            return;
        }
        require(e.values.size()==cols,"unexpected FFN trace width");
        if (e.site==d::Site::ffn_gate) {
            require(!ready && !visits[index],"duplicate or disordered gate");
            std::copy(e.values.begin(),e.values.end(),gate.begin());
            previous_layer=e.layer;
            previous_position=e.position;
            ready=true;
            return;
        }
        require(ready && previous_layer==e.layer && previous_position==e.position,"unmatched up");
        auto* dst=positions.data()+index*cols;
        for (U j=0;j<cols;++j) {
            // Same expression and rounding as released qcpu.cpp feed_forward().
            const double a=gate[j],z=std::exp(-std::abs(a));
            const double y=a*((a>=0 ? 1. : z)/(1.+z))*e.values[j];
            require(std::isfinite(y) && std::abs(y)<=std::numeric_limits<float>::max(),"non-finite trace");
            dst[j]=static_cast<float>(y);
        }
        ++visits[index];
        ready=false;
    }
    void distribution(q::Word,q::Word,q::Word,std::span<const double>) override {}
};

void capture(const char* model,const char* data,const char* logits) {
    auto store=w::Store::open(model,{window,2});
    require(store && store->catalog(),"wrong model");
    const auto vocab=b::load(*store->catalog());
    require(vocab.has_value(),"vocabulary refusal");
    const auto ids=b::encode_chat(*store->catalog(),**vocab,"2 + 2 =","Answer briefly.");
    require(ids && ids->size()==inputs,"pin requires exact prompt");
    Capture probe;
    std::stop_source src;
    auto reply=d::observe(*store,*ids,{1,U{128}<<20,U{1}<<40,q::Method::ordered,2},src.get_token(),&probe);
    require(reply && reply->ids==std::vector<q::Word>{19} && reply->stats.prefill==inputs &&
            reply->stats.decode==0 && reply->stats.kv_rows==504,"published .57 known result differs");
    auto text=(*vocab)->render(reply->ids,false);
    require(text && *text=="4" && store->verify() &&
            std::ranges::all_of(probe.visits,[](auto x){return x==1;}) &&
            std::ranges::all_of(probe.residual_before,[](auto x){return x==1;}) &&
            std::ranges::all_of(probe.residual_after,[](auto x){return x==1;}) && !probe.ready &&
            store->stats().live==0 && store->stats().peak<=window,"incomplete capture or window failure");
    save(data,probe.positions);
    save(logits,reply->logits);
    std::cout << "{\"kind\":\"capture\",\"prefill\":21,\"token_id\":19,\"visible\":\"4\","
              << "\"positions_per_layer\":21,\"layers\":[0,11,23],\"kv_rows\":504,"
              << "\"bytes\":" << probe.positions.size()*sizeof(float)
              << ",\"peak_lease_bytes\":" << store->stats().peak << "}\n";
}
void guard(const char* model) {
    auto s=w::Store::open(model,{window,1});
    require(s.has_value(),"store open failed");
    constexpr U p=3;
    n::Vector x(p*cols);
    for (U j=0;j<x.size();++j) x[j]=float(int((j*37+111)%4093)-2046)/2048;
    const auto tensor=weight(0);
    const n::Options opts;
    std::stop_source may;
    auto a=reference(*s,tensor,x,p,opts,may.get_token());
    require(a.has_value(),"reference guard failed");
    for (U width:{1,2,4,8}) {
        auto v=tiled(*s,tensor,x,p,width,opts,may.get_token());
        require(v && same(a->data,v->data) && v->max_lease<=window && s->stats().live==0,"tile/tail parity");
    }
    auto compare_error=[&](auto &store,F flux,U nrow,E code,std::stop_token stop) {
        // For qcpu-only scope, compare shared error sites directly through real released matvec.
        const auto plain=n::matvec(store,tensor,flux.first(cols),opts,stop);
        const auto batch=tiled(store,tensor,flux,nrow,2,opts,stop);
        require(!plain && !batch && plain.error().code==code && batch.error().code==code,"error parity");
        require(store.stats().live==0,"failed request left a live payload");
    };
    x[0]=std::numeric_limits<float>::quiet_NaN();
    compare_error(*s,x,p,E::nonfinite_input,may.get_token());
    x[0]=1.F;
    {
        std::stop_source stopped;
        stopped.request_stop();
        compare_error(*s,x,p,E::cancelled,stopped.get_token());
    }
    {
        require(std::fesetround(FE_DOWNWARD)==0,"could not exercise FP guard");
        try {
            compare_error(*s,x,p,E::floating_environment,may.get_token());
        } catch (...) { std::fesetround(FE_TONEAREST);throw; }
        require(std::fesetround(FE_TONEAREST)==0 && n::environment_ok(),"could not restore FP state");
    }
    {
        auto small=s->bounded_view(n::q4::bytes-1);
        require(small.has_value(),"tiny view not available");
        compare_error(*small,x,p,E::window_too_small,may.get_token());
    }
    {
        std::stop_source stopped;
        auto refused=tiled(*s,tensor,x,p,2,opts,stopped.get_token(),&stopped);
        require(!refused && refused.error().code==E::cancelled && s->stats().live==0,"post-window stop");
    }
    {
        auto refused=tiled(*s,"output.weight",x,p,2,opts,may.get_token());
        require(!refused && refused.error().code==E::invalid_shape,"do not confuse Q8 head with Q4 down");
    }
    auto retry=tiled(*s,tensor,x,p,2,opts,may.get_token());
    auto plain=reference(*s,tensor,x,p,opts,may.get_token());
    require(retry && plain && same(retry->data,plain->data) && s->verify() && s->stats().live==0,
            "no clean recovery after typed failures");
    std::cout << "{\"kind\":\"guard\",\"result\":\"PASS\",\"tile_widths\":[1,2,4,8],"
                 "\"positions\":3,\"negative_count\":6,\"purpose\":\"untimed real-matrix/synthetic-input proof\"}\n";
}

std::uint64_t cpu_ns() {
    timespec t{};
    require(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t)==0,"process CPU clock");
    return std::uint64_t(t.tv_sec)*1'000'000'000+t.tv_nsec;
}
rusage usage() {
    rusage out{};
    require(getrusage(RUSAGE_SELF,&out)==0,"rusage");
    return out;
}
void bench(const char* model,const char* file,unsigned layer,U width,std::string_view plan) {
    require(!plan.empty() && plan.size()<=64 &&
            std::ranges::all_of(plan,[](char c){ return c=='A' || c=='B' || c=='C'; }),"unexpected plan");
    auto s=w::Store::open(model,{window,1});
    require(s.has_value(),"store open failed");
    const auto tensor=weight(layer);
    const auto values=load(file,capture_values);
    const U index=layer_slot(layer)*inputs;
    const F x=F{values}.subspan(index*cols,inputs*cols);
    const F before_down=F{values}.subspan(input_values+index*rows,inputs*rows);
    const F after_down=F{values}.subspan(input_values+block_values+index*rows,inputs*rows);
    std::stop_source never;
    const auto stop=never.get_token(); // identical live, cancellable context for A/B/C
    const n::Options opts;
    const auto expected=reference(*s,tensor,x,inputs,opts,stop); // warm source, untimed oracle
    require(expected && s->stats().live==0 && s->verify(),"oracle failure");
    for (U j=0;j<before_down.size();++j) {
        const float got=static_cast<float>(double(before_down[j])+expected->data[j]);
        require(std::bit_cast<std::uint32_t>(got)==std::bit_cast<std::uint32_t>(after_down[j]),
                "reconstructed input does not match released block_output");
    }
    for (std::size_t sample=0;sample<plan.size();++sample) {
        const char mode=plan[sample];
        const auto before=usage();
        const auto t0=cpu_ns();
        const auto w0=std::chrono::steady_clock::now();
        auto got=mode=='A' ? reference(*s,tensor,x,inputs,opts,stop)
                            : tiled(*s,tensor,x,inputs,mode=='B'?width:1,opts,stop);
        const auto stopw=std::chrono::steady_clock::now();
        const auto c=cpu_ns()-t0;
        const auto after=usage();
        const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stopw-w0).count();
        require(got && same(got->data,expected->data) && s->stats().live==0 &&
                got->max_lease<=window && s->verify(),"matvec parity/window/source failure");
        const U effective=mode=='B'?width:1;
        const U tiles=(inputs+effective-1)/effective;
        require(got->blocks==tiles*weight_bytes/n::q4::bytes &&
                got->logical_bytes==tiles*weight_bytes,"byte accounting");
        std::cout << "{\"kind\":\"sample\",\"sample\":" << sample << ",\"layer\":" << layer
                  << ",\"mode\":\"" << mode << "\",\"tile\":" << effective
                  << ",\"cpu_ns\":" << c << ",\"wall_ns\":" << ns
                  << ",\"major_faults\":" << after.ru_majflt-before.ru_majflt
                  << ",\"minor_faults\":" << after.ru_minflt-before.ru_minflt
                  << ",\"involuntary\":" << after.ru_nivcsw-before.ru_nivcsw
                  << ",\"voluntary\":" << after.ru_nvcsw-before.ru_nvcsw
                  << ",\"rss_high_water_kib\":" << after.ru_maxrss
                  << ",\"logical_bytes\":" << got->logical_bytes
                  << ",\"decoded_blocks\":" << got->blocks
                  << ",\"windows\":" << got->windows << ",\"max_lease\":" << got->max_lease
                  << ",\"live_lease_bytes\":" << s->stats().live << ",\"ordered_updates\":" << inputs*cols*rows
                  << ",\"f32_values\":" << got->data.size()
                  << ",\"released_block_output_values\":" << after_down.size()
                  << ",\"f32_fnv64\":\"" << std::hex << digest(got->data) << std::dec << "\"}\n";
    }
}
int main(int argc,char** argv) {
    try {
        require(argc>=3,"syntax: guard MODEL | capture MODEL ACT LOGITS | bench MODEL ACT LAYER TILE PLAN");
        const std::string_view mode=argv[1];
        if (mode=="guard" && argc==3) guard(argv[2]);
        else if (mode=="capture" && argc==5) capture(argv[2],argv[3],argv[4]);
        else if (mode=="bench" && argc==7)
            bench(argv[2],argv[3],static_cast<unsigned>(std::stoul(argv[4])),std::stoul(argv[5]),argv[6]);
        else require(false,"unexpected command");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "SCRATCH_PROBE: " << e.what() << '\n';
        return 2;
    }
}

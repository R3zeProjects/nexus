#include "../dense/fixture.hpp"
#include "../../src/qcpu_detail.hpp"

#include <atomic>
#include <cfenv>
#include <limits>
#include <thread>

namespace {
namespace q=titan::qcpu::v1;
namespace d=titan::dense::v1;
namespace n=titan::numeric::v1;
namespace dt=q::detail;
using namespace sample;
using E=q::Error;
using Limits=std::numeric_limits<float>;

struct Tiny {
    dense_test::Image spec;
    cc::Owner m;
    Bytes bytes;
    explicit Tiny(bool separate=true,W context=37,bool packed=false):spec(1,separate) {
        spec.dims.c=context;
        for (auto& t:spec.tensors) t.type=packed && t.name=="token_embd.weight"?2U:0U;
        m=spec.catalog();
        bytes=spec.bytes();
        std::fill(bytes.begin()+static_cast<std::ptrdiff_t>(m->header().data_offset),bytes.end(),B{});
    }
    void put(V key,W index,float x) {
        const auto* t=m->tensor(key);
        CHECK(t && t->code==0 && index<t->bytes/4);
        const auto packed=std::bit_cast<std::array<B,4>>(x);
        std::copy(packed.begin(),packed.end(),bytes.begin()+static_cast<std::ptrdiff_t>(t->start+4U*index));
    }
    void nonzero() {
        for (W j=0;j<32;++j) {
            put("blk.0.attn_norm.weight",j,1);
            put("blk.0.ffn_norm.weight",j,1);
            put("output_norm.weight",j,1);
        }
        put("token_embd.weight",32,1);
        put("token_embd.weight",33,1);
        put("blk.0.attn_q.bias",0,2);
        put("blk.0.attn_k.bias",0,1);
        put("blk.0.attn_v.bias",0,1);
        put("blk.0.attn_output.weight",0,.5F);
        put("blk.0.ffn_gate.weight",1,-.125F);
        put("blk.0.ffn_up.weight",0,.25F);
        put("blk.0.ffn_down.weight",0,.5F);
        if (m->tensor("output.weight")) {
            put("output.weight",32*2,1);
            put("output.weight",32*3,1);
            put("output.weight",0,-1);
        }
    }
    wt::Store open(U cap=4096) const {
        return sample::open(std::make_shared<Source>(bytes),cap);
    }
};
constexpr W one[]{1},pair[]{1,1};
void rejected(const q::Result& r,E why) {
    if (r || r.error().code!=why)
        std::cerr << "expected " << int(why) << ", got " << (r ? "success" : q::reason(r.error())) << '\n';
    CHECK(!r && r.error().code==why && !q::reason(r.error()).empty());
}
void layout(const q::Result& r,d::Error why) {
    rejected(r,E::layout);
    CHECK(r.error().layout.code==why);
}
void numeric(const q::Result& r,n::Error why) {
    rejected(r,E::numeric);
    CHECK(r.error().numeric.code==why);
}
void zeros() {
    for (bool separate:{true,false}) {
        auto store=Tiny(separate).open();
        const auto r=q::run(store,one,{3});
        CHECK(r && r->ids==std::vector<W>({0,0,0}));
        CHECK(r->logits==std::vector<float>(273));
        CHECK(r->stats.prefill==1 && r->stats.decode==2 && r->stats.kv_rows==3);
        CHECK(r->stats.history==12 && r->stats.outputs==3);
        CHECK(store.stats().live==0 && store.stats().slots==0);
        Tiny explicit_or_shared(separate);explicit_or_shared.nonzero();
        auto s=explicit_or_shared.open();
        const auto predicted=q::run(s,one);
        CHECK(predicted && predicted->ids.front()==(separate?2U:1U));
    }
}
void exact() {
    Tiny model;model.nonzero();
    auto a=model.open(256),b=model.open();
    const auto x=q::run(a,pair);
    q::Options o{};o.method=q::Method::fused;
    const auto y=q::run(b,pair,o);
    CHECK(x && y && x->logits==y->logits && x->ids==y->ids);
    CHECK(x->ids==std::vector<W>{2} && x->logits.size()==273);
    // For the chosen sparse weights every V is (1,0,...); softmax weights sum to 1.
    // Residual (1,1,0,...) becomes (1.5,1,0,...); only FFN neuron 0 is nonzero.
    const double eps=1.e-6F;
    const double rms=std::sqrt(3.25/32+eps);
    const double gate=-.125/rms, up=.375/rms;
    const double h=1.5+.5*gate/(1+std::exp(-gate))*up;
    const double answer=h/std::sqrt((h*h+1)/32+eps);
    for (W i=0;i<273;++i) {
        const double expected=i==2 || i==3 ? answer : (i==0 ? -answer : 0);
        CHECK(std::abs(x->logits[i]-expected)<1.e-6);
    }
    CHECK(x->stats.prefill==2 && !x->stats.decode && x->stats.outputs==1 && x->stats.history==4);
    CHECK(a.stats().peak<=256 && a.stats().live==0);
}
void inputs() {
    auto s=Tiny(true,2).open();
    rejected(q::run(s,{}),E::invalid_prompt);
    std::vector<W> large(32769);
    rejected(q::run(s,large),E::invalid_prompt);
    for (W id:{273U,UINT32_MAX}) {
        const W bad[]{1,id};
        rejected(q::run(s,bad),E::invalid_id);
    }
    for (W steps:{0U,257U,UINT32_MAX}) rejected(q::run(s,one,{steps}),E::invalid_steps);
    layout(q::run(s,pair,{2}),d::Error::context_exceeded);
    CHECK(s.stats().peak==0);
    CHECK(q::run(s,pair,{1}) && q::run(s,one,{2}));
    const W last[]{272};CHECK(q::run(s,last));
    auto wider=Tiny(true,32768).open();
    large.pop_back();
    layout(q::run(wider,large,{2}),d::Error::context_exceeded);
    CHECK(wider.stats().peak==0);
}
struct Denied final:std::pmr::memory_resource {
    void* do_allocate(std::size_t,std::size_t) override {throw std::bad_alloc{};}
    void do_deallocate(void*,std::size_t,std::size_t) override {}
    bool do_is_equal(const std::pmr::memory_resource& m) const noexcept override {return this==&m;}
};
void quotas() {
    Tiny model;
    auto s=model.open(256);
    U weights=0;for (const auto& t:model.spec.tensors) weights+=t.bytes();
    // d=32, f=64, v=273, k=16, L=1, P=1; unpacked scratch=6800.
    const q::Options full{1,6928,weights};
    layout(q::run(s,one,{1,6927,weights}),d::Error::budget_exhausted);
    layout(q::run(s,one,{1,6928,weights-1}),d::Error::weight_limit);
    layout(q::run(model.open(255),one,full),d::Error::window_too_small);
    layout(q::run(s,one,{1,UINT64_MAX,weights}),d::Error::invalid_limits);
    rejected(q::run(s,one,{1,6928,weights,static_cast<q::Method>(8)}),E::invalid_method);
    CHECK(s.stats().peak==0);
    auto pass=q::run(s,one,full);
    CHECK(pass && pass->budget.kv_bytes==128 && pass->budget.work_bytes==6928);
    s.reset();
    layout(q::run(s,one),d::Error::storage);
    auto denied=wt::Store::attach(std::make_shared<Source>(model.bytes),{256,1,{},std::make_shared<Denied>()});
    CHECK(denied);
    auto failed=q::run(*denied,one);
    numeric(failed,n::Error::storage);
    CHECK(failed.error().numeric.storage.code==wt::Error::allocation_failed);
    CHECK(!denied->stats().live && !denied->stats().slots);
}
void bad_weights() {
    for (float bad:{Limits::infinity(),-Limits::infinity(),Limits::quiet_NaN()}) {
        for (const auto& [key,index]:std::initializer_list<std::pair<V,W>>{
                 {"token_embd.weight",32},{"blk.0.attn_q.bias",0},{"blk.0.attn_k.bias",1},
                 {"blk.0.attn_v.bias",0},{"blk.0.attn_norm.weight",1},{"blk.0.ffn_norm.weight",2},
                 {"output_norm.weight",0},{"output.weight",3}}) {
            Tiny f;f.put(key,index,bad);
            auto s=f.open();
            numeric(q::run(s,one),n::Error::nonfinite_weight);
            CHECK(s.stats().live==0);
        }
    }
    Tiny packed(true,37,true);
    const auto at=packed.m->tensor("token_embd.weight")->start+18;
    packed.bytes[at]=B{0};packed.bytes[at+1]=B{0x7c};
    numeric(q::run(packed.open(),one),n::Error::nonfinite_weight);
    Tiny over;over.nonzero();
    over.put("blk.0.attn_norm.weight",0,Limits::max());
    rejected(q::run(over.open(),one),E::arithmetic);
    auto valid=Tiny{}.open();
    const int before=std::fegetround();
    CHECK(std::fesetround(FE_DOWNWARD)==0);
    const auto r=q::run(valid,one);
    CHECK(std::fegetround()==FE_DOWNWARD && std::fesetround(before)==0);
    numeric(r,n::Error::floating_environment);
    CHECK(q::run(valid,one));
}
struct Tap final : dt::Observer {
    std::stop_source stop;
    bool cancel=false;
    U states{},distributions{};
    void state(dt::State s) override {
        ++states;
        CHECK(s.layer==0 && s.position<3 && !s.values.empty());
        if (cancel && s.site==dt::Site::block_output && s.position==0) stop.request_stop();
    }
    void distribution(W layer,W pos,W head,std::span<const double> probs) override {
        ++distributions;
        CHECK(layer==0 && head<4 && probs.size()==pos+1);
        double sum=0;
        for (const auto p:probs) {CHECK(p>=0 && p<=1);sum+=p;}
        CHECK(std::abs(sum-1)<1.e-12);
    }
};
void recovery() {
    Tiny f;f.nonzero();
    auto data=std::make_shared<Source>(f.bytes);
    auto s=sample::open(data,256);
    std::stop_source stop;stop.request_stop();
    rejected(q::run(s,pair,{},stop.get_token()),E::cancelled);
    CHECK(s.stats().peak==0);
    Tap t;t.cancel=true;
    rejected(dt::observe(s,pair,{},t.stop.get_token(),&t),E::cancelled);
    CHECK(!s.stats().live && t.states==13);
    data->fault=cc::Error::model_file_io_error;
    const auto failed=q::run(s,one);
    numeric(failed,n::Error::storage);
    CHECK(failed.error().numeric.storage.cause==cc::Error::model_file_io_error);
    data->fault=cc::Error::ok;
    auto held=s.read("output.weight",{0,256});CHECK(held);
    const auto busy=q::run(s,one);
    numeric(busy,n::Error::storage);
    CHECK(busy.error().numeric.storage.code==wt::Error::budget_exhausted);
    held->reset();
    auto after=q::run(s,pair);
    CHECK(after && after->ids==std::vector<W>{2} && !s.stats().live);
    data->fault=cc::Error::model_source_changed;
    numeric(q::run(s,pair),n::Error::storage);
    CHECK(!s.stats().slots);
}
void prefix() {
    Tiny f;f.nonzero();
    auto s=f.open();
    Tap tap;
    const auto a=dt::observe(s,one,{3},{},&tap);
    CHECK(a && a->ids==std::vector<W>({2,2,2}));
    CHECK(tap.states==39 && tap.distributions==12 && a->stats.kv_rows==3 && a->stats.history==12);
    const W extended[]{1,2,2};
    const auto b=q::run(s,extended);
    CHECK(b && a->logits==b->logits && b->stats.prefill==3 && b->stats.decode==0);
    CHECK(b->stats.outputs==1 && a->stats.outputs==3);
    std::atomic<int> valid{};
    {
        std::jthread threads[2];
        for (auto& t:threads) t=std::jthread([&]{
            auto isolated=wt::Store::attach(std::make_shared<Source>(f.bytes));
            if (!isolated) return;
            const auto r=q::run(*isolated,one,{3});
            if (r && r->ids==a->ids && r->logits==a->logits && !isolated->stats().live) ++valid;
        });
    }
    CHECK(valid==2);
}
class CancelOnProjection final : public cc::SourceV1 {
    Bytes data_;
    U first_,end_;
public:
    std::stop_source* cancel{};
    bool hit=false;
    CancelOnProjection(Bytes bytes,U first,U end):data_(std::move(bytes)),first_(first),end_(end) {}
    U extent() const noexcept override { return data_.size(); }
    cc::Error verify() const noexcept override { return cc::Error::ok; }
    cc::Error read(U pos,std::span<B> out) noexcept override {
        const auto info=cc::Memory(data_).read(pos,out);
        if (cancel && pos<end_ && out.size()>0 && pos+out.size()>first_) {
            hit=true;
            cancel->request_stop();
        }
        return info;
    }
};
void projection_pair() {
    Tiny model;model.nonzero();
    q::Options parallel{2};parallel.projection_workers=2;
    const auto run=[&](const Tiny& fixture) {
        auto s=wt::Store::attach(std::make_shared<Source>(fixture.bytes),{1024,2});
        CHECK(s);
        auto result=dt::observe(*s,pair,parallel,{},nullptr);
        CHECK(!s->stats().live && !s->stats().slots && s->stats().peak<=1024);
        return result;
    };
    auto baseline=wt::Store::attach(std::make_shared<Source>(model.bytes),{1024,1});
    CHECK(baseline);
    const auto a=q::run(*baseline,pair,{2}),b=run(model);
    CHECK(a && b && a->ids==b->ids);
    CHECK(std::ranges::equal(std::as_bytes(std::span(a->logits)),std::as_bytes(std::span(b->logits))));
    CHECK(a->stats.prefill==b->stats.prefill && a->stats.decode==b->stats.decode &&
          a->stats.history==b->stats.history && a->stats.kv_rows==b->stats.kv_rows &&
          a->stats.outputs==b->stats.outputs && a->budget.work_bytes==b->budget.work_bytes);
    rejected(dt::observe(*baseline,pair,parallel,{},nullptr),E::invalid_projection_workers);
    rejected(q::run(*baseline,pair,parallel),E::invalid_projection_workers);
    const auto literal=q::run_text(*baseline,"abc",parallel);
    CHECK(!literal && literal.error()=="invalid_projection_workers");

    // Gate has precedence even when up also fails on a different arithmetic error.
    Tiny faulty;faulty.nonzero();
    faulty.put("blk.0.ffn_up.weight",0,Limits::max());
    numeric(run(faulty),n::Error::output_overflow);
    faulty.put("blk.0.ffn_gate.weight",1,Limits::infinity());
    numeric(run(faulty),n::Error::nonfinite_weight);

    const auto* up=model.m->tensor("blk.0.ffn_up.weight");
    CHECK(up);
    auto source=std::make_shared<CancelOnProjection>(model.bytes,up->start,up->start+up->bytes);
    auto concurrent=wt::Store::attach(source,{1024,2});
    CHECK(concurrent);
    std::stop_source stop;source->cancel=&stop;
    rejected(dt::observe(*concurrent,pair,parallel,stop.get_token(),nullptr),E::cancelled);
    CHECK(source->hit && !concurrent->stats().live && !concurrent->stats().slots);
    source->cancel=nullptr;
    auto recovered=dt::observe(*concurrent,pair,parallel,{},nullptr);
    CHECK(recovered && recovered->ids==a->ids && recovered->logits==a->logits);
}
void group(int i) {
    switch (i) {
    case 1:zeros();break;case 2:exact();break;case 3:inputs();break;case 4:quotas();break;
    case 5:bad_weights();break;case 6:recovery();break;case 7:prefix();break;
    case 8:projection_pair();break;
    default:CHECK(false);
    }
}
} // namespace
int main(int n,char**v){return test::run(n,v,8,group);}

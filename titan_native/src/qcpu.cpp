#include "qcpu_detail.hpp"
#include "titan/qwen2_chat.hpp"

#include <algorithm>
#include <cmath>
#include <future>
#include <limits>
#include <new>

namespace titan::qcpu::v1 {
namespace {
using E=Error;
using R=schema::Role;
using S=detail::Site;
using Vector=num::Vector;
using Values=std::span<const float>;
namespace bpe=titan::qwen2::v1;

struct Stops final {
    std::optional<Word> eos{},endoftext{};
    [[nodiscard]] bool matches(Word id) const noexcept { return eos==id || endoftext==id; }
};

void ensure(bool ok,E e=E::internal_error) {
    if (!ok) throw Failure{e};
}
void poll(std::stop_token stop) {
    ensure(!stop.stop_requested(),E::cancelled);
}
float finite(double x) {
    ensure(std::isfinite(x) && std::abs(x)<=std::numeric_limits<float>::max(),E::arithmetic);
    return static_cast<float>(x);
}
Vector take(num::Result<Vector> r) {
    if (!r) {
        ensure(r.error().code!=num::Error::cancelled,E::cancelled);
        throw Failure{E::numeric,{},r.error()};
    }
    return std::move(*r);
}
void add(Vector& dst,Values src) {
    ensure(dst.size()==src.size());
    for (Count j=0;j<dst.size();++j) dst[j]=finite(double(dst[j])+src[j]);
}
struct RopeCache final {
    Word depth = 0, half = 0, cached_pos = 0;
    bool has_pos = false;
    std::vector<double> denom, cos_v, sin_v;

    explicit RopeCache(const schema::Shape& shape)
        : depth(shape.heads.depth), half(depth / 2), denom(half), cos_v(half), sin_v(half) {
        for (Word i = 0; i < half; ++i) {
            denom[i] = std::pow(double(shape.base), double(i) / half);
        }
    }
    void prepare(Word position) {
        if (!position || (has_pos && cached_pos == position)) return;
        for (Word i = 0; i < half; ++i) {
            const auto phase = double(position) / denom[i];
            cos_v[i] = std::cos(phase);
            sin_v[i] = std::sin(phase);
        }
        cached_pos = position;
        has_pos = true;
    }
    void rotate(Vector& x, Word position) {
        if (!position) return;
        prepare(position);
        // NeoX: split each head into two halves. Never rotate V.
        for (Word i = 0; i < half; ++i) {
            const double c = cos_v[i], s = sin_v[i];
            for (Count p = i; p < x.size(); p += depth) {
                const double a = x[p], b = x[p + half];
                x[p] = finite(a * c - b * s);
                x[p + half] = finite(b * c + a * s);
            }
        }
    }
};

struct Location final { Word layer,position; };
struct Context final {
    const wt::Store& store;
    const schema::Schema& model;
    num::Options math;
    std::stop_token stop;
    detail::Observer* observer;
    const wt::Store* projection_pair;

    View name(R role,Word layer) const {
        const auto slot=model.slot(role,layer);
        ensure(slot.has_value());
        return model.entries()[*slot].name;
    }
    Vector row(R role,Word layer,Word idx=0) const {
        return take(num::read_row(store,name(role,layer),idx,math,stop));
    }
    Vector linear(R role,Word layer,Values x) const {
        return take(num::matvec(store,name(role,layer),x,math,stop));
    }
    Vector biased(R role,R bias,Word layer,Values x) const {
        auto y=linear(role,layer,x);
        add(y,row(bias,layer));
        return y;
    }
    Vector norm(R role,Word layer,Values x) const {
        auto weights=row(role,layer);
        ensure(!x.empty() && weights.size()==x.size());
        double sum=0;
        for (auto v:x) sum+=double(v)*v;
        const double divisor=std::sqrt(sum/double(x.size())+model.shape().epsilon);
        for (Count i=0;i<x.size();++i) weights[i]=finite(double(weights[i])*x[i]/divisor);
        return weights;
    }
    void trace(Location at,S site,Values values) const {
        if (observer) observer->state({site,at.layer,at.position,values});
        poll(stop);
    }
};

class KV final {
    const schema::Shape& shape_;
    Vector data_;
    Stats& stats_;
    std::vector<double> scores_;
    Count start(Location at) const {
        return (Count{at.position}*shape_.axes.layers+at.layer)*2*shape_.heads.kv;
    }
public:
    KV(const schema::Shape& shape,Count bytes,Stats& stats)
        : shape_(shape),data_(bytes/sizeof(float)),stats_(stats) {}
    KV(const KV&)=delete;
    KV(KV&&)=delete;
    KV& operator=(const KV&)=delete;
    KV& operator=(KV&&)=delete;
    ~KV()=default;

    void put(Location at,Values k,Values v) {
        const auto width=shape_.heads.kv;
        const auto pos=start(at);
        ensure(k.size()==width && v.size()==width && pos==stats_.kv_rows*2*width &&
               pos+2*width<=data_.size());
        auto* dst=data_.data()+pos;
        std::copy(k.begin(),k.end(),dst);
        std::copy(v.begin(),v.end(),dst+width);
        ++stats_.kv_rows;
    }
    Vector attention(const Context& ctx,Location at,Values q) {
        const auto& h=shape_.heads;
        const auto depth=h.depth;
        const double scale=std::sqrt(double(depth));
        Vector joined(q.size());
        scores_.resize(at.position+1);
        auto& scores=scores_;
        for (Word head=0;head<h.count;++head) {
            poll(ctx.stop);
            const auto from=head*depth;
            const auto group=head/(h.count/h.groups);
            const auto offset=group*depth;
            for (Word t=0;t<=at.position;++t) {
                if (!(t%64)) poll(ctx.stop);
                const auto k=start({at.layer,t})+offset;
                double dot=0;
                for (Word j=0;j<depth;++j) dot+=double(q[from+j])*data_[k+j];
                scores[t]=dot/scale;
                if (t<at.position) ++stats_.history;
            }
            const auto top=*std::max_element(scores.begin(),scores.end());
            double total=0;
            for (auto& score:scores) {
                score=std::exp(score-top);
                total+=score;
            }
            ensure(std::isfinite(total) && total>=1.,E::arithmetic);
            for (auto& score:scores) score/=total;
            if (ctx.observer) ctx.observer->distribution(at.layer,at.position,head,scores);
            for (Word j=0;j<depth;++j) {
                if (!(j%16)) poll(ctx.stop);
                double value=0;
                for (Word t=0;t<=at.position;++t)
                    value+=scores[t]*data_[start({at.layer,t})+h.kv+offset+j];
                joined[from+j]=finite(value);
            }
        }
        return joined;
    }
};

void attend(const Context& c,KV& cache,RopeCache& rope,Location at,Vector& x) {
    const Word l=at.layer;
    c.trace(at,S::hidden,x);
    const auto h=c.norm(R::attn_norm,l,x);
    c.trace(at,S::normalized,h);
    auto q=c.biased(R::query,R::query_bias,l,h);
    auto k=c.biased(R::key,R::key_bias,l,h);
    const auto v=c.biased(R::value,R::value_bias,l,h);
    c.trace(at,S::q_pre,q);
    c.trace(at,S::k_before_rotation,k);
    c.trace(at,S::v,v);
    rope.rotate(q,at.position);
    rope.rotate(k,at.position);
    c.trace(at,S::q,q);
    c.trace(at,S::k,k);
    cache.put(at,k,v);
    const auto joined=cache.attention(c,at,q);
    c.trace(at,S::attention,joined);
    add(x,c.linear(R::attention_output,l,joined));
    c.trace(at,S::attention_residual,x);
}
void feed_forward(const Context& c,Location at,Vector& x) {
    const Word l=at.layer;
    const auto h=c.norm(R::ffn_norm,l,x);
    c.trace(at,S::ffn_norm,h);
    Vector gate,up;
    if (const auto* pair=c.projection_pair) {
        // Both views are bounded by half the original shared window. Matvec
        // still checks its own FP environment and uses the same ordered rows.
        // Consume gate first; the last async future joins even if gate throws.
        // The helper never touches KV, observer, residuals or any published result.
        auto right=std::async(std::launch::async,[&] {
            return take(num::matvec(*pair,c.name(R::up,l),h,c.math,c.stop));
        });
        gate=take(num::matvec(*pair,c.name(R::gate,l),h,c.math,c.stop));
        up=right.get();
    } else {
        gate=c.linear(R::gate,l,h);
        up=c.linear(R::up,l,h);
    }
    c.trace(at,S::ffn_gate,gate);
    c.trace(at,S::ffn_up,up);
    for (Count j=0;j<gate.size();++j) {
        if (!(j%1024)) poll(c.stop);
        const double a=gate[j],z=std::exp(-std::abs(a));
        gate[j]=finite(a*((a>=0 ? 1. : z)/(1.+z))*up[j]);
    }
    add(x,c.linear(R::down,l,gate));
    c.trace(at,S::block_output,x);
}
Reply execute(const Context& c,Prompt ids,const schema::Budget& budget,Word steps,Stops ends) {
    Reply r{{},{},{},budget};
    r.ids.reserve(steps);
    KV cache(c.model.shape(),budget.kv_bytes,r.stats);
    RopeCache rope(c.model.shape());
    const auto count=static_cast<Word>(ids.size())+steps-1;
    for (Word p=0;p<count;++p) {
        poll(c.stop);
        const auto id=p<ids.size() ? ids[p] : r.ids.back();
        auto x=c.row(R::embedding,schema::global,id);
        for (Word l=0;l<c.model.shape().axes.layers;++l) {
            attend(c,cache,rope,{l,p},x);
            feed_forward(c,{l,p},x);
        }
        if (p<ids.size()) ++r.stats.prefill;
        else ++r.stats.decode;
        if (p+1<ids.size()) continue;
        const auto h=c.norm(R::final_norm,schema::global,x);
        r.logits=c.linear(R::logits,schema::global,h);
        ensure(!r.logits.empty() && r.logits.size()==c.model.shape().axes.vocab);
        const auto best=std::max_element(r.logits.begin(),r.logits.end());
        r.ids.push_back(static_cast<Word>(best-r.logits.begin()));
        ++r.stats.outputs;
        if (ends.matches(r.ids.back())) break;
    }
    const auto stopped=!r.ids.empty() && ends.matches(r.ids.back());
    ensure((stopped || r.stats.outputs==steps) &&
           r.stats.kv_rows==(r.stats.prefill+r.stats.decode)*c.model.shape().axes.layers);
    return r;
}
} // namespace

Result detail::observe(const wt::Store& s,Prompt ids,Options o,std::stop_token stop,
                       detail::Observer* observer,std::optional<Word> eos,
                       std::optional<Word> endoftext) noexcept {
    try {
        poll(stop);
        ensure(!ids.empty() && ids.size()<=schema::max_positions,E::invalid_prompt);
        ensure(o.steps && o.steps<=max_steps,E::invalid_steps);
        ensure(o.method==Method::ordered || o.method==Method::fused,E::invalid_method);
        ensure(o.projection_workers==1 || o.projection_workers==2,E::invalid_projection_workers);
        std::optional<wt::Store> pair;
        if (o.projection_workers==2) {
            ensure(s.window_slots()>=2,E::invalid_projection_workers);
            auto view=s.bounded_view(s.capacity()/2);
            ensure(view.has_value(),E::invalid_projection_workers);
            pair.emplace(std::move(*view));
        }
        if (!num::environment_ok()) throw Failure{E::numeric,{},{num::Error::floating_environment}};
        const schema::Request req{ids.size()+o.steps-1,o.work_bytes,o.weight_bytes};
        auto plan=schema::evaluate(s,req,false,stop);
        if (!plan) {
            ensure(plan.error().code!=schema::Error::cancelled,E::cancelled);
            throw Failure{E::layout,plan.error()};
        }
        for (auto id:ids) ensure(id<plan->model->shape().axes.vocab,E::invalid_id);
        poll(stop);
        const num::Options math{num::max_values,o.method==Method::ordered?num::ordered:num::fused};
        const Context c{s,*plan->model,math,stop,observer,pair ? &*pair : nullptr};
        auto r=execute(c,ids,plan->budget,o.steps,{eos,endoftext});
        if (auto verify=s.verify(stop);!verify) {
            poll(stop);
            throw Failure{E::layout,{schema::Error::storage,verify.error()}};
        }
        poll(stop);
        return r;
    } catch (const Failure& f) {return std::unexpected(f);}
      catch (const std::bad_alloc&) {return std::unexpected(Failure{E::allocation_failed});}
      catch (...) {return std::unexpected(Failure{E::internal_error});}
}
Result run(const wt::Store& store,Prompt ids,Options o,std::stop_token stop) noexcept {
    if (o.projection_workers!=1) return std::unexpected(Failure{E::invalid_projection_workers});
    return detail::observe(store,ids,o,stop,nullptr);
}
namespace {
TextResult render(const wt::Store& store,const bpe::Vocabulary& vocab,Prompt ids,Options o,Stops ends,
                  std::stop_token stop) noexcept {
    auto reply=detail::observe(store,ids,o,stop,nullptr,ends.eos,ends.endoftext);
    if (!reply) return std::unexpected(reason(reply.error()));
    const bool stopped=ends.matches(reply->ids.back());
    const auto visible=Prompt{reply->ids}.first(reply->ids.size()-(stopped ? 1U : 0U));
    auto bytes=vocab.render(visible,false,stop);
    if (!bytes) return std::unexpected(bpe::reason(bytes.error()));
    if (auto verify=store.verify(stop);!verify) return std::unexpected(wt::reason(verify.error()));
    return TextReply{std::move(*reply),std::move(*bytes),stopped};
}
} // namespace
TextResult run_text(const wt::Store& store,View text,Options o,Stop policy,
                    std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(View{"cancelled"});
    if (o.projection_workers!=1) return std::unexpected(View{"invalid_projection_workers"});
    if (policy!=Stop::length && policy!=Stop::eos) return std::unexpected(View{"invalid_policy"});
    if (text.empty()) return std::unexpected(View{"invalid_prompt"});
    if (text.size()>bpe::max_input) return std::unexpected(View{"input_limit"});
    const auto* catalog=store.catalog();
    if (!catalog) return std::unexpected(wt::reason({wt::Error::store_closed}));
    const auto vocab=bpe::load(*catalog,stop);
    if (!vocab) return std::unexpected(bpe::reason(vocab.error()));
    const auto ids=(*vocab)->encode(text,{bpe::Special::literal},stop);
    if (!ids) return std::unexpected(bpe::reason(ids.error()));
    const auto ends=policy==Stop::eos ? Stops{(*vocab)->eos()} : Stops{};
    return render(store,**vocab,*ids,o,ends,stop);
}
TextResult run_chat(const wt::Store& store,View prompt,std::optional<View> system,Options o,
                    Stop policy,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(View{"cancelled"});
    if (policy!=Stop::length && policy!=Stop::eos) return std::unexpected(View{"invalid_policy"});
    if (prompt.size()>bpe::max_input || (system && system->size()>bpe::max_input-prompt.size()))
        return std::unexpected(View{"input_limit"});
    const auto* catalog=store.catalog();
    if (!catalog) return std::unexpected(wt::reason({wt::Error::store_closed}));
    const auto vocab=bpe::load(*catalog,stop);
    if (!vocab) return std::unexpected(bpe::reason(vocab.error()));
    const auto ids=bpe::encode_chat(*catalog,**vocab,prompt,system,stop);
    if (!ids) return std::unexpected(ids.error());
    const auto ends=policy==Stop::eos ? Stops{(*vocab)->eos(),(*vocab)->bos()} : Stops{};
    return render(store,**vocab,*ids,o,ends,stop);
}
View reason(Failure f) noexcept {
    switch (f.code) {
    case E::cancelled:return "cancelled";
    case E::invalid_prompt:return "invalid_prompt";
    case E::invalid_id:return "invalid_id";
    case E::invalid_steps:return "invalid_steps";
    case E::invalid_method:return "invalid_method";
    case E::invalid_projection_workers:return "invalid_projection_workers";
    case E::numeric:return num::reason(f.numeric);
    case E::layout:return schema::reason(f.layout);
    case E::arithmetic:return "arithmetic";
    case E::allocation_failed:return "allocation_failed";
    case E::internal_error:return "internal_error";
    }
    return "internal_error";
}
} // namespace titan::qcpu::v1

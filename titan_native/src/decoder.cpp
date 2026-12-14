#include "decoder_detail.hpp"
#include "delta.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <string>

namespace titan::decoder::v1 {
namespace {
using detail::checkpoint;
using detail::ensure;
using E=Error;
using Vector=num::Vector;
using Values=std::span<const float>;

float checked(double x) {
    ensure(std::isfinite(x) && std::abs(x)<=std::numeric_limits<float>::max(),E::arithmetic);
    return static_cast<float>(x);
}

Vector take(num::Result<Vector> result) {
    if (!result) {
        if (result.error().code==num::Error::cancelled) throw Failure{E::cancelled};
        throw Failure{E::numeric,result.error()};
    }
    return std::move(*result);
}

void add(Vector& residual,Values delta) {
    for (Count i=0;i<residual.size();++i)
        residual[i]=checked(double(residual[i])+delta[i]);
}

void rotate(Vector& x,const detail::Shape& shape,Count position) {
    const Count depth=shape.heads.depth;
    for (Count j=0;j<depth;j+=2) {
        const double phase=double(position)/std::pow(shape.base,double(j)/double(depth));
        const double c=std::cos(phase),s=std::sin(phase);
        for (Count i=j;i<x.size();i+=depth) {
            const double u=x[i],v=x[i+1];
            x[i]=checked(u*c-v*s);
            x[i+1]=checked(v*c+u*s);
        }
    }
}

// Cold storage keeps the original layer-major layout. The optional private
// tape groups all layers of one position. Each head slice is [all K | all V].
class Cache final {
    Vector storage_;
    Count width_,positions_;
    detail::Prefix* rows_;
public:
    Cache(const detail::Plan& plan,detail::Prefix* rows)
        : storage_(rows ? 0 : plan.kv_bytes/sizeof(float)),width_(plan.shape.heads.kv),
          positions_(plan.positions),rows_(rows) {}
    [[nodiscard]] Count prepared() const noexcept { return rows_ ? rows_->size() : 0; }
    void save(auto* journal,CheckpointWork& work,Count input,std::stop_token stop) {
        if (!journal) return;
        const auto& config=journal->config();
        const auto n=rows_->size();
        if ((n<input || config.decode) && n%config.stride==0) {
            if (journal->capture(*rows_,stop)) ++work.captured;
            else ++work.skipped;
        }
    }
    void open(Count pos,Token id) {
        if (rows_) rows_->append(pos,id);
    }
    void append(Count layer,Count pos,Values k,Values v) {
        auto* dest=rows_ ? rows_->row(pos).data()+2*width_*layer
                         : storage_.data()+2*width_*(layer*positions_+pos);
        std::copy(k.begin(),k.end(),dest);
        std::copy(v.begin(),v.end(),dest+width_);
    }
    [[nodiscard]] Values at(Count layer,Count pos) const {
        if (rows_) return rows_->row(pos).subspan(2*width_*layer,2*width_);
        return Values{storage_}.subspan(2*width_*(layer*positions_+pos),2*width_);
    }
};

struct Attention final {
    const Cache& cache;
    Count layer,position;
    const detail::Heads& heads;
    std::stop_token stop;

    // Softmax is evaluated in double after removing the largest score.
    [[nodiscard]] Vector apply(Values q) const {
        Vector output(q.size());
        std::vector<double> scores(position+1);
        const Count depth=heads.depth;
        const double scale=std::sqrt(double(depth));
        for (Count a=0;a<heads.count;++a) {
            checkpoint(stop);
            const Count group=a/(heads.count/heads.groups);
            const Count offset=group*depth;
            for (Count p=0;p<=position;++p) {
                if (!(p%64)) checkpoint(stop);
                const auto keys=cache.at(layer,p);
                double dot=0;
                for (Count j=0;j<depth;++j) dot+=double(q[a*depth+j])*keys[offset+j];
                scores[p]=dot/scale;
            }
            const double top=*std::max_element(scores.begin(),scores.end());
            double total=0;
            for (auto& s:scores) {
                s=std::exp(s-top);
                total+=s;
            }
            ensure(total>=1 && std::isfinite(total),E::arithmetic);
            for (Count j=0;j<depth;++j) {
                if (!(j%32)) checkpoint(stop);
                double v=0;
                for (Count p=0;p<=position;++p)
                    v+=scores[p]*cache.at(layer,p)[heads.kv+offset+j];
                output[a*depth+j]=checked(v/total);
            }
        }
        return output;
    }
};

class Execution final {
    const wt::Store& store_;
    const detail::Plan& plan_;
    num::Options numeric_;
    std::stop_token stop_;
    Cache cache_;

    [[nodiscard]] Vector row(View key,Count index=0) const {
        return take(num::read_row(store_,key,index,numeric_,stop_));
    }
    [[nodiscard]] Vector linear(View key,Values x) const {
        return take(num::matvec(store_,key,x,numeric_,stop_));
    }
    [[nodiscard]] Vector normalize(View key,Values x) const {
        Vector w=row(key);
        double sum=0;
        for (float v:x) sum+=double(v)*v;
        const double divisor=std::sqrt(sum/double(x.size())+plan_.shape.epsilon);
        for (Count j=0;j<x.size();++j) w[j]=checked(double(w[j])*x[j]/divisor);
        return w;
    }

    void attention(Vector& x,const std::string& block,Count layer,Count pos) {
        auto h=normalize(block+"attn_norm.weight",x);
        auto q=linear(block+"attn_q.weight",h);
        auto k=linear(block+"attn_k.weight",h);
        auto v=linear(block+"attn_v.weight",h);
        rotate(q,plan_.shape,pos);
        rotate(k,plan_.shape,pos);
        cache_.append(layer,pos,k,v);
        const Attention operation{cache_,layer,pos,plan_.shape.heads,stop_};
        const auto values=operation.apply(q);
        add(x,linear(block+"attn_output.weight",values));
    }

    void feed_forward(Vector& x,const std::string& block) const {
        const auto h=normalize(block+"ffn_norm.weight",x);
        auto gate=linear(block+"ffn_gate.weight",h);
        const auto up=linear(block+"ffn_up.weight",h);
        for (Count j=0;j<gate.size();++j) {
            if (!(j%1024)) checkpoint(stop_);
            const double a=gate[j];
            const double z=std::exp(-std::abs(a));
            const double sigmoid=(a>=0 ? 1. : z)/(1.+z);
            gate[j]=checked(a*sigmoid*up[j]);
        }
        add(x,linear(block+"ffn_down.weight",gate));
    }

public:
    Execution(const wt::Store& store,const detail::Plan& plan,Options opts,std::stop_token stop,
              detail::Prefix* rows)
        : store_(store),plan_(plan),numeric_{num::max_values,opts.reduce},stop_(stop),cache_(plan,rows) {}

    [[nodiscard]] Reply decode(Prompt input,Token steps,const Options& opts,detail::Recovery recovery) {
        Reply reply{{},{},plan_.kv_bytes,plan_.workspace};
        reply.ids.reserve(steps);
        reply.reused_tokens=cache_.prepared();
        for (Count pos=reply.reused_tokens;pos<plan_.positions;++pos) {
            checkpoint(stop_);
            const Token token=pos<input.size() ? input[pos] : reply.ids.back();
            cache_.open(pos,token);
            auto x=row("token_embd.weight",token);
            for (Count i=0;i<plan_.shape.axes.layers;++i) {
                const auto block=std::string("blk.")+std::to_string(i)+".";
                attention(x,block,i,pos);
                feed_forward(x,block);
            }
            ++reply.forwarded_tokens;
            if (recovery.delta) cache_.save(recovery.delta,reply.checkpoints,input.size(),stop_);
            else cache_.save(recovery.journal,reply.checkpoints,input.size(),stop_);
            if (pos+1<input.size()) continue;
            const auto h=normalize("output_norm.weight",x);
            auto logits=linear("output.weight",h);
            const auto best=std::max_element(logits.begin(),logits.end());
            const auto next=static_cast<Token>(best-logits.begin());
            if (opts.stop_id && *opts.stop_id==next) {
                reply.stopped=true;
                reply.logits=std::move(logits);
                break;
            }
            reply.ids.push_back(next);
            if (opts.sink) {
                checkpoint(stop_);
                ensure(opts.sink->write(next),E::sink_rejected);
                checkpoint(stop_);
            }
            if (pos+1==plan_.positions) reply.logits=std::move(logits);
        }
        checkpoint(stop_);
        return reply;
    }
};
struct Request final { const wt::Store& store; detail::Prefix* rows; detail::Recovery recovery{}; };
Result execute(Request req,Prompt input,Token steps,Options opts,std::stop_token stop) noexcept {
    try {
        const auto plan=detail::admit(req.store,input,steps,opts,stop);
        auto* journal=req.recovery.journal;
        auto* delta=req.recovery.delta;
        ensure(!journal || !delta,E::invalid_request);
        bool restored=false;
        if (req.rows) {
            if (req.recovery.restore_only) {
                ensure(journal || delta,E::invalid_request);
                req.rows->discard();
            }
            const auto values=plan.kv_bytes/plan.positions/sizeof(float);
            (void)req.rows->start(input,{plan.positions,values,plan.workspace},opts.bytes);
            if (journal) {
                journal->filter(input);
                if (!req.rows->size()) restored=journal->restore(input,*req.rows,stop);
            }
            if (delta && !req.rows->size()) restored=delta->restore(input,*req.rows,stop);
        }
        auto reply=Execution{req.store,plan,opts,stop,req.rows}.decode(input,steps,opts,req.recovery);
        reply.checkpoints.restored=restored;
        return reply;
    } catch (const Failure& error) { return std::unexpected(error); }
      catch (const std::bad_alloc&) { return std::unexpected(Failure{E::allocation_failed}); }
      catch (...) { return std::unexpected(Failure{E::internal_error}); }
}

} // namespace

Result run(const wt::Store& s,Prompt input,Token steps,Options opts,std::stop_token stop) noexcept {
    return execute({s,nullptr},input,steps,opts,stop);
}
Result detail::resume(Binding owner,Prompt input,Token steps,Options opts,std::stop_token stop) noexcept {
    auto reply=execute({owner.store,&owner.rows,owner.recovery},input,steps,opts,stop);
    if (!reply) {
        owner.rows.discard();
        if (owner.recovery.journal) owner.recovery.journal->clear();
        if (owner.recovery.delta) owner.recovery.delta->clear();
    }
    return reply;
}

View reason(Failure f) noexcept {
    switch (f.code) {
    case E::cancelled: return "cancelled";
    case E::store_closed: return "store_closed";
    case E::invalid_request: return "invalid_request";
    case E::invalid_limits: return "invalid_limits";
    case E::unsupported_architecture: return "unsupported_architecture";
    case E::unsupported_feature: return "unsupported_feature";
    case E::invalid_metadata: return "invalid_metadata";
    case E::invalid_tensor: return "invalid_tensor";
    case E::unsupported_layout: return "unsupported_layout";
    case E::invalid_id: return "invalid_id";
    case E::context_exceeded: return "context_exceeded";
    case E::budget_exhausted: return "budget_exhausted";
    case E::numeric: return num::reason(f.detail);
    case E::arithmetic: return "arithmetic";
    case E::allocation_failed: return "allocation_failed";
    case E::internal_error: return "internal_error";
    case E::sink_rejected: return "sink_rejected";
    }
    return "internal_error";
}
} // namespace titan::decoder::v1

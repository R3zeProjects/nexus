#pragma once
#include "nexus_next/decode.hpp"
#include <llama.h>

namespace nexus::next::bridge {
namespace decoded=::nexus::next::v1::decode;
#ifdef NEXT_BITS
using DecodePolicy=decoded::Longest;
#else
using DecodePolicy=decoded::Recent;
#endif
using Decoder=decoded::DecoderV1<DecodePolicy>;

template<class Config>
inline decoded::Program decode_plan(const Config& cfg,std::size_t limit,const llama_vocab* vocab,
                                    llama_context* context,bool can_trim) {
    const auto source=cfg.top1 ? decoded::Source::graph :
        cfg.stock_greedy ? decoded::Source::stock : decoded::Source::raw;
    const auto size=llama_vocab_n_tokens(vocab);
    if (size<1) throw std::invalid_argument("invalid_vocabulary");
    const auto depth=(cfg.draft && !can_trim) ? llama_n_rs_seq(context):0U;
    return {{static_cast<std::size_t>(cfg.ctx),static_cast<std::size_t>(cfg.batch),
             static_cast<std::size_t>(cfg.micro),limit,static_cast<std::size_t>(size)},
            {static_cast<std::size_t>(cfg.draft),static_cast<std::size_t>(cfg.draft_min),
             depth,can_trim,cfg.checkpoint_decode},source};
}

// Non-owning per-request C API bridge. Callbacks are references, not type-erased heap objects.
template<class Engine,class Delivery,class Submit,class Capture>
class DecodePort final:public decoded::PortV1 {
    Engine& host_;
    Delivery& deliver_;
    Submit& submit_;
    Capture& capture_;
public:
    DecodePort(Engine& host,Delivery& emit,Submit& process,Capture& save)
        :host_(host),deliver_(emit),submit_(process),capture_(save) {}
    void start() override {llama_sampler_reset(host_.greedy.get());}
    void trace() override {
        if (host_.config.profile_cpu) {llama_synchronize(host_.ctx.get());host_.workers.decode_trace(true);}
    }
    void poll() override {host_.limits.control();}
    decoded::Scores logits(int row) override {
        const auto* ptr=llama_get_logits_ith(host_.ctx.get(),row);
        if (!ptr) return {};
        return {ptr,static_cast<std::size_t>(llama_vocab_n_tokens(host_.vocab))};
    }
    decoded::Id stock(int row) override {
        return llama_sampler_sample(host_.greedy.get(),host_.ctx.get(),row);
    }
    decoded::Id sampled(int row) override {return llama_get_sampled_token_ith(host_.ctx.get(),row);}
    bool terminal(decoded::Id t) override {return llama_vocab_is_eog(host_.vocab,t);}
    void send(decoded::Id t) override {deliver_(t);}
    void advance(decoded::Ids block,bool replay) override {
        if (replay) host_.process(block.data(),static_cast<int>(block.size()));
        else submit_(block);
    }
    void checkpoint() override {capture_();}
    std::int64_t trim(std::size_t valid) override {
        llama_synchronize(host_.ctx.get());
        auto port=host_.sequence_io();
        return port.remove_after(valid) ? port.last():-1;
    }
    void clear() override {host_.reset_active();}
};
} // namespace nexus::next::bridge

// Source compatibility with the original conformance tests only. Do not define
// a second external nx::greedy_index; the original CPU library still defines its own.
namespace nx::next_decode_api {
using VerifyStats=::nexus::next::v1::decode::Attempts;
using Candidate=::nexus::next::v1::decode::Candidate;
inline Candidate propose(const ::nexus::next::v1::decode::Sequence& evaluated,std::int32_t token,
                         std::size_t extra,std::size_t minimum) {
    return ::nexus::next::bridge::DecodePolicy::propose(evaluated,token,extra,minimum);
}
inline std::int32_t greedy_index(const float* ptr,std::int32_t n) {
    if (!ptr || n<1) throw std::invalid_argument("missing_logits");
    return ::nexus::next::bridge::DecodePolicy::pick({ptr,static_cast<std::size_t>(n)});
}
} // namespace nx::next_decode_api
namespace nx {
using next_decode_api::VerifyStats;
using next_decode_api::Candidate;
using next_decode_api::propose;
using next_decode_api::greedy_index;
} // namespace nx

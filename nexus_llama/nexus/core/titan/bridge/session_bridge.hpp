#pragma once

#include "nexus_next/session.hpp"
#include "wire_bridge.hpp"
#include "worker_bridge.hpp"
#include "flow_bridge.hpp"
#include <llama.h>
#include "llama-ext.h"
#include <stdexcept>

namespace nexus::next::bridge {
namespace session=::nexus::next::v1::session;
#ifdef NEXT_BITS
using SessionRoute=session::ByLength;
#else
using SessionRoute=session::Scan;
#endif
static_assert(session::RouteV1<SessionRoute>);

[[nodiscard]] inline session::Name operation(const WireJson& request) {
    const auto op=request.find("op");
    if (op==request.end()) return {};
    if (!op->is_string()) return {session::Kind::other,{}};
    return {session::Kind::text,op->get_ref<const std::string&>()};
}

[[nodiscard]] inline session::Override flow_override(const WireJson& request) {
    const auto v=request.find("prefill_ring");
    if (v==request.end()) return {};
    if (v->is_string() && *v=="auto") return {session::Form::automatic};
    if (v->is_number_unsigned()) return {session::Form::integer,v->get<std::uint64_t>()};
    if (v->is_number_integer()) {
        const auto n=v->get<std::int64_t>();
        return {session::Form::integer,n<0?std::uint64_t{0}:static_cast<std::uint64_t>(n),n<0};
    }
    return {session::Form::invalid};
}
inline int requested_flow(const WireJson& request,int configured,bool strict) {
    const auto flow=session::select_flow(configured,strict,flow_override(request));
    if (!flow) throw std::invalid_argument(flow.error().data());
    return *flow;
}

/// Вызов только на одном потоке-владельце. При ошибке канала не создавать вторичный ответ.
template<class Engine>
class SessionBindings final:public session::PortV1 {
    Engine& engine_;
    const WireJson& request_;
    wire::Parts& stream_;
    WireJson reply_;

    void status() {
        auto& pool=engine_.workers;
        auto& context=engine_.ctx;
        reply_={{"event","status"},{"vulkan",engine_.limits.vk_status()},
                {"weight_usage",pool.weight_usage()},{"bands",pool.band_usage()},
                {"residual",pool.residual_usage()},{"cpu_profile",pool.stats()},
                {"cpu_stripe_calls",pool.stripe_calls()},{"fp_lane_calls",pool.fp_calls()},
                {"graph_top1_rows",llama_nexus_top1_rows(context.get(),false)},
                {"graph_top1_gpu_rows",llama_nexus_top1_rows(context.get(),true)}};
        if (engine_.config.weight_only!="off" || engine_.config.float_only)
            reply_["observed_cache"]=engine_.observed_cache();
        if (engine_.windows) reply_["expert_views"]=engine_.windows->status();
        if (engine_.dense_windows) {
            auto views=engine_.dense_windows->status();
            views["scope"]="2D CPU encoded matmul file views; not RSS, physical cache or disk IO";
            reply_["dense_views"]=std::move(views);
        }
    }

    void synchronize() override {llama_synchronize(engine_.ctx.get());}
    void disarm() override {engine_.limits.start(0);}
    void drop_slots() override {engine_.flow_pool.drop();}
    void clear_policy() override {engine_.flow_policy=InputPlanner{};}
    void clear_history() override {engine_.reset_all();}
    void run(session::Operation op) override {
        try {
            switch (op) {
            case session::Operation::generate: reply_=engine_.generate(request_,stream_);break;
            case session::Operation::audit: reply_=engine_.audit(audit_timeout(request_));break;
            case session::Operation::reset: reply_={{"event","reset"}};break;
            case session::Operation::status: status();break;
            default: throw std::invalid_argument("unknown_operation");
            }
        } catch (const WireJson::exception&) {throw session::InvalidFields{};}
    }
    void observe() override {
        auto& history=engine_.history;
        const auto memory=engine_.limits.sample_host();
        const auto& count=history.counts();
        const auto& archive=history.archive();
        try {
            reply_.update({{"calls",engine_.calls},{"hits",engine_.hits},
                  {"snapshots",history.size()},{"snapshot_bytes",history.bytes()},
                  {"snapshot_full_raw_bytes",history.full_bytes()},
                  {"snapshot_last_logical_increment",archive.marginal_bytes()},
                  {"snapshot_latest_bytes",archive.latest_bytes()},
                  {"snapshot_older_tail_bytes",archive.tail_bytes()},
                  {"captured_total",count.captured},{"skipped_total",count.skipped},
                  {"fallback_total",count.fallback},{"answer_bytes",history.answers().bytes()},
                  {"working_bytes",memory.rss},{"peak_working_bytes",memory.peak}});
        } catch (const WireJson::exception&) {throw session::InvalidFields{};}
    }
    void reject(std::string_view reason) override {reply_={{"event","error"},{"reason",reason}};}
public:
    SessionBindings(Engine& engine,const WireJson& request,wire::Parts& stream)
        :engine_(engine),request_(request),stream_(stream) {}
    WireJson serve(session::Coordinator& owner) {
        const auto result=owner.process<SessionRoute>(operation(request_),*this);
        if (result==session::Result::busy) throw std::runtime_error("session_busy");
        if (result==session::Result::retired) throw std::runtime_error("session_retired");
        return std::move(reply_);
    }
};
} // namespace nexus::next::bridge

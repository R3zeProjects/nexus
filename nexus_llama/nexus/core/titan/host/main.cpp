#include "limits.hpp"
#include "prefix-delta.hpp"
#include "qwen4-chat.hpp"
#include "greedy.hpp"
#include "batch_bridge.hpp"
#include <ggml-nexus-profile.h>
#include <ggml-nexus-kv.h>
#include "verify-window.hpp"
#include "../../mtp-draft.hpp"
#include "transport.hpp"
#include "flow-policy.hpp"
#ifndef NEXUS_REFERENCE
#include "flow-pool.hpp"
#endif
#include <llama.h>
#include "llama-ext.h"
#ifndef NEXUS_REFERENCE
#include "dispatch.hpp"
#include "expert-window.hpp"
#include "context_bridge.hpp"
#endif
#ifdef NEXUS_REFERENCE
#include "llama-model.h"
#include <map>
#include <unordered_set>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include "session_bridge.hpp"
#include <memory>
#include <string>
#include <vector>

namespace nx {
#ifdef NEXUS_REFERENCE
constexpr const char * product = "llama.cpp-reference";
#else
constexpr const char * product = "nexus-engine";
#endif

void emit(const JSON & result) {
    ::nexus::next::bridge::write_json(*std::cout.rdbuf(),result);
}

using Model = ::nexus::next::bridge::LoadedModel;
using Context = ::nexus::next::bridge::RunningContext;
using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

struct Backend {
    Backend() { ggml_backend_load_all(); llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

// ggml otherwise creates and frees a temporary CPU threadpool per graph
// when it has none. Bind it after context creation; release after the context.
class WorkerPool {
    ggml_threadpool_t pool = nullptr;
    using Release = void(*)(ggml_threadpool_t);
    Release release = nullptr;
    using Stripes=int64_t(*)(ggml_threadpool_t,int);
    Stripes stripes=nullptr;
    nx_cpu_profile_fn_v1 profiler=nullptr;
    nx_cpu_profile_v1 sample{};
    nx_cpu_fp_fn_v1 fp_fn=nullptr;
    std::unique_ptr<nx_weight_stats_v1> weight_stats;
    std::unique_ptr<nx_band_stats_v1> bands;
    std::unique_ptr<nx_residual_stats_v1> residual_stats;
    std::unique_ptr<nx_dag_stats_v1> dag_stats;
    std::unique_ptr<nx_factor_stats_v1> factor_stats;
    nx_cpu_trace_fn_v1 trace_fn=nullptr;
    std::unique_ptr<nx_decode_trace_v1> trace, prefill;
    static JSON critical(const nx_decode_trace_v1 * trace) {
        if (!trace) return nullptr;
        const char * names[]={"q4_0","q5_0","q8_0","q4_K","q5_K","q6_K","other","f16","bf16","f32","q5_1","q4_1"};
        JSON buckets=JSON::object(),lanes=JSON::array();
        for (size_t i=0;i<12;++i) buckets[names[i]]={{"calls",trace->calls[i]},
            {"logical_weight_bytes",trace->bytes[i]},{"wall_us",trace->wall_us[i]},
            {"finish_spread_us",trace->span_us[i]},{"pipeline_worker0_body_us",trace->queue_us[i]},
            {"pipeline_calls",trace->queue_calls[i]}};
        for (size_t i=0;i<trace->threads;++i) {
            auto & x=trace->lane[i];
            lanes.push_back({{"id",i},{"body_us",x.body_us},{"tail_us",x.tail_us},
                             {"last_count",x.last_count},{"calls",x.calls},{"rows",x.rows},{"blocks",x.blocks}});
        }
        return {{"graphs",trace->graphs},{"graph_us",trace->graph_us},{"dropped",trace->dropped},
                {"matvec",buckets},{"lanes",lanes}};
    }
public:
    void configure_weights(const std::string & mode) {
        if (mode=="off") return;
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev || !pool) throw std::runtime_error("weight_only_pool_missing");
        const auto reg=ggml_backend_dev_backend_reg(dev);
        const auto fn=reinterpret_cast<nx_cpu_weight_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_weight_only_v1"));
        weight_stats=std::make_unique<nx_weight_stats_v1>();
        if (!fn || fn(pool,mode=="fused"?2:1,weight_stats.get())<0)
            throw std::runtime_error("weight_only_not_available");
        const auto dag=reinterpret_cast<nx_cpu_dag_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_dag_v1"));
        if (mode=="fused" && dag) {
            dag_stats=std::make_unique<nx_dag_stats_v1>();
            dag(pool,dag_stats.get());
        }
        const auto factor=reinterpret_cast<nx_cpu_factor_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_factor_v1"));
        if (mode=="fused" && factor) {
            factor_stats=std::make_unique<nx_factor_stats_v1>();
            factor(pool,factor_stats.get());
        }
    }
#ifndef NEXUS_REFERENCE
    void configure_dense_views(ExpertWindow * views) {
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev || !pool) throw std::runtime_error("dense_window_pool_missing");
        auto reg=ggml_backend_dev_backend_reg(dev);
        const auto fn=reinterpret_cast<nx_cpu_dense_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_dense_v1"));
        if (!fn || fn(pool,ExpertWindow::dense_lookup,views)!=0)
            throw std::runtime_error("dense_window_backend_unavailable");
    }
    void configure_views(ExpertWindow * windows) {
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev || !pool) throw std::runtime_error("expert_window_pool_missing");
        auto reg=ggml_backend_dev_backend_reg(dev);
        const auto fn=reinterpret_cast<nx_cpu_views_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_views_v1"));
        if (!fn || fn(pool,ExpertWindow::lookup,windows)!=0)
            throw std::runtime_error("expert_window_backend_unavailable");
    }
#endif
    void configure_bands(const std::string & mode) {
        if (mode=="legacy") return;
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev || !pool) throw std::runtime_error("bands_pool_missing");
        const auto reg=ggml_backend_dev_backend_reg(dev);
        const auto fn=reinterpret_cast<nx_cpu_band_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_bands_v1"));
        bands=std::make_unique<nx_band_stats_v1>();
        if (!fn || fn(pool,bands.get())!=0) throw std::runtime_error("bands_not_available");
    }
    JSON band_usage() const {
        if (!bands) return nullptr;
        return {{"products",bands->products},{"rows",bands->rows},{"jobs",bands->jobs},
                {"legacy_jobs",bands->legacy_jobs},{"direct_pair_rows",bands->direct_pair_rows}};
    }
    void configure_residual(const std::string & mode) {
        if (mode=="baseline") return;
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev || !pool) throw std::runtime_error("residual_pool_missing");
        const auto reg=ggml_backend_dev_backend_reg(dev);
        const auto fn=reinterpret_cast<nx_cpu_residual_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_residual_v1"));
        residual_stats=std::make_unique<nx_residual_stats_v1>();
        const int request=mode=="lean"?1:2;
        if (!fn || fn(pool,request,residual_stats.get())!=request) throw std::runtime_error("residual_not_available");
    }
    JSON residual_usage() const {
        if (!residual_stats) return nullptr;
        nx_residual_lane_v1 s{};
        for (auto & x:residual_stats->lane) {
            s.eligible+=x.eligible; s.skipped+=x.skipped; s.restored+=x.restored;
            s.eligible_elements+=x.eligible_elements; s.skipped_elements+=x.skipped_elements;
            s.restored_elements+=x.restored_elements; s.zero_rows+=x.zero_rows; s.cold_bytes+=x.cold_bytes;
        }
        return {{"scope","cumulative split-SwiGLU up dots; not tokens, RSS or DRAM"},
            {"eligible",s.eligible},{"skipped",s.skipped},{"restored",s.restored},
            {"eligible_elements",s.eligible_elements},{"skipped_elements",s.skipped_elements},
            {"restored_elements",s.restored_elements},{"unread_rows",s.zero_rows},{"logical_unread_bytes",s.cold_bytes}};
    }
    JSON weight_usage() const {
        if (!weight_stats) return nullptr;
        uint64_t fast=0,slow=0,fast_id=0,slow_id=0,expanded=0,shared_cols=0;
        for (auto & lane:weight_stats->lane) {
            fast+=lane.fast;slow+=lane.slow;fast_id+=lane.fast_routed;slow_id+=lane.slow_routed;
            expanded+=lane.expanded;shared_cols+=lane.shared_cols;
        }
        JSON cost=nullptr;
        if (factor_stats) {
            const auto & c=*factor_stats;
            cost={{"scope","logical operand counts; dense SIMD only; not DRAM traffic"},
                  {"single_column",c.tiles_single_column?"tiles":"factor"},{"q5_K_blocks",c.q5_blocks},{"q6_K_blocks",c.q6_blocks},{"q4_K_blocks",c.q4_blocks},
                  {"prefill_rows",c.prefill_rows},{"rectangle_rows",c.rectangle_rows},
                  {"rectangle_dots",c.shared_dot_count},{"prior_input_bytes",4*c.prior_input},
                  {"prior_weight_bytes",4*c.prior_weights},{"current_input_bytes",4*c.current_input},
                  {"current_weight_bytes",4*c.current_weights}};
        }
        JSON paths=nullptr;
        if (dag_stats) {
            const auto & d=*dag_stats;
            paths={{"scope","eligible routed prefill only; logical counts, not RAM traffic"},
                   {"attempts",d.attempts},{"planned",d.planned},{"planning_us",d.planner_us},
                   {"borrowed_workspace_bytes",d.workspace},{"previous_slots",d.logical_slots},
                   {"current_slots",d.expanded_slots},{"masked_slots",d.masked},{"repeated_groups",d.shared},
                   {"singleton_groups",d.direct},{"shared_widths",{d.paths[0],d.paths[1],d.paths[2]}},
                   {"previous_encoded_bytes",d.prior_bytes},{"current_encoded_bytes",d.current_bytes},
                   {"previous_weight_elements",d.prior_elements},{"current_weight_elements",d.current_elements}};
        }
        return {{"route_dag",paths},{"paired_decode_rows",dag_stats?dag_stats->pair_dot_rows:0},
                {"shared_input_bytes",dag_stats?dag_stats->pair_avoided_input_bytes:0},{"matrix_factors",cost},{"graphs_checked",weight_stats->graphs},{"products",weight_stats->calls},
                {"routed_products",weight_stats->routed},{"fused_rows",fast},{"reference_rows",slow},
                {"dense",{{"scheduled",weight_stats->expected_dense},{"entered",weight_stats->calls-weight_stats->routed},
                          {"fused_rows",fast-fast_id},{"reference_rows",slow-slow_id}}},
                {"routed",{{"scheduled",weight_stats->expected_routed},{"entered",weight_stats->routed},
                           {"fused_rows",fast_id},{"reference_rows",slow_id}}},
                {"simd_prefill_rows",expanded},{"shared_prefill_dot_products",shared_cols},
                {"completed_graph_discrepancies",weight_stats->completed_discrepancies},
                {"scratch_bytes_per_worker_limit",65536}};
    }
    void configure_float(const std::string & mode) {
        if (mode=="auto" || mode=="stock") return;
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev || !pool) throw std::runtime_error("fp_worker_pool_required");
        auto reg=ggml_backend_dev_backend_reg(dev);
        fp_fn=reinterpret_cast<nx_cpu_fp_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_fp_v1"));
        if (!fp_fn || fp_fn(pool,mode=="fused"?1:2)<0) throw std::runtime_error("fp_lane_unavailable");
    }
    int64_t fp_calls() const { return fp_fn ? fp_fn(pool,-1):0; }
    bool active() const { return pool!=nullptr; }
    bool striped() const { return stripes!=nullptr; }
    int64_t stripe_calls() const { return stripes ? stripes(pool,-1) : 0; }
    void set_bands(bool enabled) {
        if (!stripes || stripes(pool,enabled?1:0)<0) throw std::runtime_error("cpu_transport_switch_failed");
    }
    bool profiling() const { return profiler!=nullptr; }
    void decode_trace(bool enable) { if (trace_fn) trace_fn(pool,enable?trace.get():prefill.get()); }
    JSON stats() const {
        if (!profiler) return nullptr;
        JSON rows=JSON::object();
        const char * names[]={"q4_0","q5_0","q8_0","q4_K","q5_K","q6_K","other"};
        for (size_t i=0;i<7;++i) rows[names[i]]={{"calls",sample.calls[i]},{"stripe_calls",sample.striped[i]},
                                                       {"worker0_us",sample.matvec_us[i]}};
        return {{"worker0_graph_us",sample.graph_us},{"matvec",rows},{"decode",critical(trace.get())},{"prefill",critical(prefill.get())}};
    }
    void bind(llama_context * ctx, int threads, int batch_threads, bool direct, bool profile) {
        auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) return;
        auto reg=ggml_backend_dev_backend_reg(dev);
        using Create=ggml_threadpool_t(*)(ggml_threadpool_params *);
        auto create=reinterpret_cast<Create>(ggml_backend_reg_get_proc_address(reg,"ggml_threadpool_new"));
        release=reinterpret_cast<Release>(ggml_backend_reg_get_proc_address(reg,"ggml_threadpool_free"));
        if (!create || !release) return;
        auto params=ggml_threadpool_params_default(std::max(threads,batch_threads));
        params.poll=100;
        pool=create(&params);
        if (pool && profile) {
            profiler=reinterpret_cast<nx_cpu_profile_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_profile_v1"));
            if (profiler) profiler(pool,&sample);
            trace_fn=reinterpret_cast<nx_cpu_trace_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_trace_v1"));
            if (trace_fn) {
                trace=std::make_unique<nx_decode_trace_v1>();
                prefill=std::make_unique<nx_decode_trace_v1>();
                prefill->include_matrix_columns=1;
            }
        }
        if (pool && direct) {
            stripes=reinterpret_cast<Stripes>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_stripes_v1"));
            if (stripes && stripes(pool,1)<0) stripes=nullptr;
        }
        if (pool) llama_attach_threadpool(ctx,pool,pool);
    }
    ggml_threadpool_t handle() const noexcept { return pool; }
    WorkerPool() = default;
    WorkerPool(const WorkerPool &) = delete;
    WorkerPool & operator=(const WorkerPool &) = delete;
    ~WorkerPool() { if (pool) release(pool); }
};

class Engine {
    template<class> friend class ::nexus::next::bridge::SessionBindings;
    ::nexus::next::v1::session::Coordinator coordinator;
    template<class,class,class,class> friend class ::nexus::next::bridge::DecodePort;
    Limits limits;
    Config & config;
    ggml_backend_dev_t device_list[2] = {nullptr, nullptr};
    Model model;
#ifndef NEXUS_REFERENCE
    std::unique_ptr<ExpertWindow> windows, dense_windows;
#endif
    WorkerPool workers;
    Context ctx;
    Batch batch{nullptr, llama_batch_ext_free};
    MtpDrafter mtp;
#ifndef NEXUS_REFERENCE
    ::nexus::next::bridge::InputArena flow_pool;
    ::nexus::next::bridge::InputPlanner flow_policy;
#endif
    Sampler greedy{nullptr, llama_sampler_free};
    const llama_vocab * vocab = nullptr;
    llama_memory_t memory = nullptr;
    ::nexus::next::bridge::History history;
    ::nexus::next::bridge::AuditPool audit_pool;
    double checkpoint_ms = 0;
    size_t host_room() const {
        const auto h = host_snapshot();
        return ::nexus::next::bridge::room(::nexus::next::bridge::host(
            h.available, h.rss, config.ram_free_mib, config.working_mib));
    }
    Tokens& active=history.active();
    double model_load_ms = 0, context_init_ms = 0;
    bool can_trim = false;
    std::optional<llama_token> pending_continuation;
    uint64_t calls = 0, hits = 0;

    Tokens tokenize(const JSON& request) {
        return ::nexus::next::bridge::encode_request(model.get(),vocab,request,config.ctx);
    }

    auto sequence_io() {
        return ::nexus::next::bridge::StateIo{ctx.get(),memory,[this]{return host_room();}};
    }
    void reset_active() {
        pending_continuation.reset();
        mtp.reset();
        auto io=sequence_io();
        history.clear_active(io);
    }
    void reset_all() {
        pending_continuation.reset();
        mtp.reset();
        auto io=sequence_io();
        history.reset(io);
    }

    using Packet=::nexus::next::v1::batch::Request;
    using Outputs=::nexus::next::v1::batch::Outputs;
    void execute_rows(llama_batch_ext* slot,const Packet& frame) {
        ::nexus::next::bridge::ComputePort device{ctx.get(),slot,dense_windows.get(),windows.get(),limits};
        ::nexus::next::v1::batch::submit(device,frame,
            {static_cast<size_t>(config.ctx),static_cast<size_t>(config.batch),config.sync_chunk},active);
    }
    void process(const int32_t* tokens,int count,bool every_output=false,bool packed=false) {
        limits.check();
        if (!tokens || count<1 || count>config.batch) throw std::runtime_error("batch_rejected");
        const Packet frame{{tokens,static_cast<size_t>(count)},active.size(),
                           every_output?Outputs::all:Outputs::last};
        if (::nexus::next::bridge::prepare(batch.get(),frame)<0)
            throw std::runtime_error(packed && count==1?"decode_pack_rejected":"batch_rejected");
        execute_rows(batch.get(),frame);
    }

    void snapshot(Image& image) {
        limits.check();
        const auto started=Clock::now();
        auto io=sequence_io();
        (void)history.capture(io,image);
        checkpoint_ms+=ms(started);
        limits.check();
    }

    JSON audit(int timeout) {
        limits.start(timeout);
        if (!history.delta()) throw std::invalid_argument("delta_required");
        const auto start=Clock::now();
        const auto room=host_room();
        const auto required=history.archive().largest_restore();
        auto reservation=::nexus::next::bridge::reserve_audit(
            audit_pool,config.states_mib,start,room,required);
        const auto report=history.audit(room,[this]{limits.control();});
        return {{"event","audit"},{"verified",report.verified},{"verified_bytes",report.bytes},
                {"scratch_bytes",report.scratch},{"elapsed_ms",ms(start)}};
    }

    void append_piece(std::string& text,llama_token id) const {
        ::nexus::next::bridge::append_token(vocab,text,id);
    }

    int request_flow(const JSON& r) const {
        return ::nexus::next::bridge::requested_flow(r,config.prefill_ring,config.weight_only!="off");
    }

    JSON generate(const JSON & r,::nexus::next::v1::wire::Parts& fragments) {
        const auto start = Clock::now();
        const int requested_flow=request_flow(r);
        const auto [limit, timeout] = ::nexus::next::bridge::limits(r, config.ctx);
        limits.start(timeout);
        limits.check();
        auto io=sequence_io();
        if (history.enter(io,r.value("namespace",std::string{}),r.value("reset",false))) {
            pending_continuation.reset();
            mtp.reset();
#ifndef NEXUS_REFERENCE
            flow_pool.drop();
#endif
        }
        if (config.profile_cpu) { llama_synchronize(ctx.get()); workers.decode_trace(false); }
        const bool adaptive=config.cpu_stripes=="adaptive";
        ::nexus::next::bridge::TransportControl transport_control;
        const auto& feedback=transport_control.stats();
        if (adaptive) {
            llama_synchronize(ctx.get());
            workers.set_bands(false);
        }
        const bool continue_last = r.value("continue_last", false);
        const bool reuse = config.reuse && r.value("reuse", true);
        const bool stream = r.value("stream", false);
        const bool cache = !continue_last && history.can_cache(reuse,true) && r.value("cache",true);
        Tokens ids;
        if (continue_last) {
            if (!reuse || !pending_continuation || active.empty()) {
                throw std::invalid_argument("continuation_unavailable");
            }
            ids = active;
            ids.push_back(*pending_continuation);
            pending_continuation.reset();
        } else {
            ids = tokenize(r);
        }
        ::nexus::next::bridge::check_window(ids.size(), limit, config.ctx);
        if (cache) {
            if (const auto * a = history.answers().get(ids,limit)) {
                ++hits;
                return {{"event","result"},{"path","answer_cache"},{"output",a->text},{"token_ids",a->output},
                        {"finish_reason",a->finish},{"input_tokens",ids.size()},{"generated_tokens",0},
                        {"prompt_tokens_evaluated",0},{"reused_tokens",0},{"generator_calls",0},
                        {"ttft_ms",nullptr},{"elapsed_ms",ms(start)},{"decode_ms",0.0}};
            }
        }
        ++calls;
        Image image;
        size_t workspace_peak = 0;
        const auto before = checkpoint_ms;
        const auto route = continue_last ? std::string("kv_continue") : history.resume(io,ids,{reuse,can_trim,r.value("restore_only",false)});
        const auto reused=active.size();
        const ::nexus::next::v1::history::Cadence cuts{
            static_cast<size_t>(config.stride),history.enabled() && reuse,config.checkpoint_decode};
        const size_t split=cuts.on && config.prefill_policy=="stride" ? cuts.stride : 0;
        auto after_batch=[&](size_t first) {
            if (cuts.crossed(first,active.size(),ids.size())) {
                snapshot(image);
                workspace_peak=std::max(workspace_peak,image.capacity());
            }
        };
        const ::nexus::next::v1::flow::Range input_range{
            reused,ids.size(),static_cast<size_t>(config.batch),split};
        InputFlowStats flow;
        PackMeter meter;
        size_t created=0;
        const char * serial_reason=nullptr;
        if (!requested_flow || mtp.enabled()) {
#ifndef NEXUS_REFERENCE
            flow_pool.drop();
#endif
            while (active.size() < ids.size()) {
                const auto part = next_span(active.size(),ids.size(),config.batch,split);
                process(ids.data()+part.first,int(part.count));
                if (mtp.enabled()) mtp.on_target_prefill_batch(ids.data()+part.first, part.first, part.count);
                after_batch(part.first);
            }
        }
#ifndef NEXUS_REFERENCE
        else if (reused<ids.size()) {
            using Ns=std::chrono::nanoseconds;
            const auto tick=Clock::now();
            auto decision=flow_policy.decide(requested_flow,input_range,
                requested_flow==1 ? FlowPolicy::min_room : host_room());
            serial_reason=decision.reason;
            const size_t slots=decision.slots;
            const auto arena_lease=flow_pool.begin(ctx.get(),slots);
            created=arena_lease.created();
            // Host preparation and context execution write disjoint fields.
            // Read the meter only after the producer is joined by input_flow.
            flow=::nexus::next::v1::flow::run<::nexus::next::bridge::SplitRule>(input_range,slots,
                [&](size_t i,InputSpan part) {
                    const auto from=Clock::now();
                    const Packet packet{{ids.data()+part.first,part.count},part.first,
                                        part.last?Outputs::last:Outputs::none};
                    const auto recycled=::nexus::next::bridge::prepare(arena_lease.get(i),packet);
                    if (recycled<0) throw std::runtime_error("input_pack_rejected");
                    meter.reused_rows+=size_t(recycled);
                    meter.pack_ns+=std::chrono::duration_cast<Ns>(Clock::now()-from).count();
                },
                [&](size_t i,InputSpan part) {
                    limits.check();
                    if (part.first!=active.size()) throw std::runtime_error("input_order");
                    const auto from=Clock::now();
                    execute_rows(arena_lease.get(i),{{ids.data()+part.first,part.count},part.first,
                                                     part.last?Outputs::last:Outputs::none});
                    meter.compute_ns+=std::chrono::duration_cast<Ns>(Clock::now()-from).count();
                    meter.submitted+=part.count;
                    after_batch(part.first);
                });
            meter.wall_ns=std::chrono::duration_cast<Ns>(Clock::now()-tick).count();
        }
#endif
        const auto prefill_end = checkpoint_ms;
        Tokens out;
        std::string text;
        out.reserve(limit);
        double first_ms=0;
        const auto plan=::nexus::next::bridge::decode_plan(
            config,static_cast<size_t>(limit),vocab,ctx.get(),can_trim);
        const auto emit_confirmed=[&](llama_token token) {
            if (out.empty()) first_ms=ms(start);
            const auto prior=text.size();
            append_piece(text,token);
            fragments.append(stream,std::string_view{text}.substr(prior));
            out.push_back(token);
        };
        const auto capture=[&] {
            if (!cuts.step(active.size())) return;
            snapshot(image);
            workspace_peak=std::max(workspace_peak,image.capacity());
        };
        const auto dispatch_rows=[&](::nexus::next::v1::decode::Ids block) {
            const auto run=[&]{process(block.data(),static_cast<int>(block.size()),true,requested_flow!=0);};
            if (!adaptive) {run();return;}
            const auto available=[&]{return static_cast<uint64_t>(host_room());};
            const auto idle=[&]{llama_synchronize(ctx.get());};
            const auto select=[&](bool bands){workers.set_bands(bands);};
            ::nexus::next::bridge::TransportPort next_step{available,idle,select,run};
            transport_control.run(next_step,static_cast<unsigned>(config.threads));
        };
        bool eos = false;
        ::nexus::next::v1::decode::Attempts verification{};
        uint64_t decoded_replayed = 0, decoded_forward_calls = 0, decoded_rows = 0;
        bool allow_draft = false;
        const bool use_mtp = mtp.enabled() && !config.checkpoint_decode &&
                             (can_trim || llama_n_rs_seq(ctx.get()) >= unsigned(config.mtp_draft));
        if (use_mtp) {
            allow_draft = true;
            llama_sampler_reset(greedy.get());
            const auto choose = [&](int row) {
                limits.control();
                const auto t = config.top1 ? llama_get_sampled_token_ith(ctx.get(), row) :
                    config.stock_greedy ? llama_sampler_sample(greedy.get(), ctx.get(), row) :
                    nx::greedy_index(llama_get_logits_ith(ctx.get(), row), llama_vocab_n_tokens(vocab));
                if (t < 0 || t >= llama_vocab_n_tokens(vocab)) throw std::runtime_error("invalid_greedy_id");
                limits.control();
                return t;
            };
            const auto publish = [&](llama_token t) {
                if (llama_vocab_is_eog(vocab, t)) { eos = true; return false; }
                emit_confirmed(t);
                return out.size() < size_t(limit);
            };
            llama_token current = choose(-1);
            if (config.profile_cpu) { llama_synchronize(ctx.get()); workers.decode_trace(true); }
            while (publish(current)) {
                std::array<int32_t, 32> cand{};
                const size_t extra = std::min<size_t>(size_t(config.mtp_draft), size_t(limit) - out.size() - 1);
                const size_t count = mtp.propose(current, active.size(), extra, cand);
                const size_t base = active.size();
                process(cand.data(), int(count), true, false);
                ++decoded_forward_calls;
                decoded_rows += count;
                if (count == 1) {
                    mtp.commit_after_verify(base, cand.data(), 0);
                    current = choose(-1);
                    continue;
                }
                size_t kept = 0;
                for (;;) {
                    current = choose(int(kept) - int(count));
                    if (kept + 1 == count || current != cand[kept + 1]) break;
                    ++kept;
                }
                ++verification.batches;
                verification.proposed += (count - 1);
                verification.accepted += kept;
                verification.discarded += (count - 1 - kept);
                if (kept + 1 < count) {
                    llama_synchronize(ctx.get());
                    const size_t valid = base + 1 + kept;
                    if (llama_memory_seq_rm(memory, 0, llama_pos(valid), -1) &&
                        llama_memory_seq_pos_max(memory, 0) == llama_pos(valid - 1)) {
                        active.resize(valid);
                    } else {
                        Tokens confirmed(active.begin(), active.begin() + valid);
                        reset_active();
                        decoded_replayed += confirmed.size();
                        while (active.size() < confirmed.size()) {
                            const size_t n = std::min<size_t>(config.batch, confirmed.size() - active.size());
                            process(confirmed.data() + active.size(), int(n));
                            if (mtp.enabled()) mtp.on_target_prefill_batch(confirmed.data() + active.size() - n, active.size() - n, n);
                        }
                    }
                }
                mtp.commit_after_verify(base, cand.data(), kept);
                for (size_t i = 1; i <= kept; ++i) {
                    limits.control();
                    if (!publish(cand[i])) throw std::runtime_error("verification_length");
                }
            }
        } else {
            ::nexus::next::bridge::DecodePort port{*this,emit_confirmed,dispatch_rows,capture};
            const auto decoded=::nexus::next::bridge::Decoder::run(plan,active,port);
            eos=decoded.stopped;
            verification=decoded.draft;
            allow_draft=decoded.enabled;
            decoded_replayed=decoded.replayed;
            decoded_forward_calls=decoded.forward_calls;
            decoded_rows=decoded.rows;
        }
        limits.check();
        const double elapsed = ms(start);
        const std::string finish = eos ? "stop" : "length";
        if (!eos && reuse && !out.empty()) pending_continuation = out.back();
        else pending_continuation.reset();
        const auto trim_t0 = Clock::now();
        trim_ram_after_turn(config.ram_cap_mib);
#if defined(__linux__) && !defined(NEXUS_REFERENCE)
        if (exceeds_ram_cap(config.ram_cap_mib)) llama_nexus_release_mmap_working_set(model.get());
#endif
        const double trim_ms = ms(trim_t0);
        const auto host_after = host_snapshot();
        if (cache && !out.empty()) history.answers().store({ids,out,text,finish,limit});
        history.finish(reuse);
        if (!reuse) pending_continuation.reset();
        JSON transport=nullptr;
        if (adaptive) transport={{"steps",feedback.steps},{"probes",feedback.probes},{"rounds",feedback.rounds},
             {"bands_steps",feedback.band_steps},{"dynamic_steps",feedback.steps-feedback.band_steps},
             {"pressure_steps",feedback.guarded},{"lane_switches",feedback.switched},
             {"decision_changes",feedback.changes},{"selected",feedback.use_bands?"bands":"dynamic"},
             {"probe_dynamic_us",feedback.probe_shared_us},{"probe_bands_us",feedback.probe_bands_us},
             {"estimated_trial_tax_us",feedback.estimated_trial_tax_us},
             {"last_median_dynamic_us",feedback.typical_shared_us},{"last_median_bands_us",feedback.typical_bands_us}};
        JSON result = {{"event","result"},{"path",route},{"output",text},{"token_ids",out},{"transport",transport},
                {"finish_reason",finish},{"input_tokens",ids.size()},
                {"verify_enabled",allow_draft},{"verify_batches",verification.batches},
                {"draft_tokens",verification.proposed},{"accepted_draft_tokens",verification.accepted},
                {"rejected_draft_tokens",verification.discarded},{"replayed_tokens",decoded_replayed},
                {"decode_forward_calls",decoded_forward_calls},{"evaluated_decode_rows",decoded_rows},
                {"checkpoint_spare_buffer_bytes",workspace_peak},
                {"checkpoint_prefill_ms",prefill_end-before},{"checkpoint_decode_ms",checkpoint_ms-prefill_end},{"generated_tokens",out.size()},
                {"prompt_tokens_evaluated",ids.size()-reused},{"reused_tokens",reused},{"generator_calls",1},
                {"ttft_ms",first_ms > 0 ? JSON(first_ms) : JSON(nullptr)},{"elapsed_ms",elapsed},
                {"decode_ms",first_ms > 0 ? elapsed-first_ms : 0.0},{"trim_ms",trim_ms},
                {"host_ws_bytes",host_after.rss},{"host_peak_ws_bytes",host_after.peak},
                {"host_private_bytes",host_after.private_bytes}};
        if (requested_flow) {
#ifndef NEXUS_REFERENCE
            flow_policy.completed(requested_flow,input_range,history.enabled(),flow,meter);
#endif
            const size_t skipped_rows = flow.batches ? flow.batches - 1 : 0;
            const size_t output_width = config.top1 ? sizeof(llama_token) : sizeof(float)*llama_vocab_n_tokens(vocab);
            result["input_flow"] = {{"slots",flow.slots},{"requested_slots",requested_flow<0?JSON("auto"):JSON(requested_flow)},
                {"arena_slots_created",created},{"reused_sequence_rows",meter.reused_rows},
                {"prepared_rows",meter.submitted},{"pack_ns",meter.pack_ns},{"submit_ns",meter.compute_ns},
                {"pipeline_ns",meter.wall_ns},
                {"serial_reason",serial_reason ? JSON(serial_reason) : JSON(nullptr)},
                {"batches",flow.batches},{"peak_published_slots",flow.high_water},
                {"producer_full_waits",flow.blocked},{"peak_published_id_bytes",flow.live_ids_peak*sizeof(int32_t)},
                {"prompt_id_storage_bytes",ids.capacity()*sizeof(int32_t)},
                {"output_rows_not_requested",skipped_rows},{"logical_output_bytes_not_requested",skipped_rows*output_width}};
        }
        return result;
    }

public:
    explicit Engine(const Config & cfg, ::nexus::next::v1::ModelSource source,
                    ::nexus::next::v1::Entry entry) : limits(cfg), config(limits.cfg),
        history({static_cast<size_t>(::nexus::next::bridge::bytes(cfg.answers_mib).count()),
                 static_cast<size_t>(::nexus::next::bridge::bytes(cfg.states_mib).count()),
                 static_cast<size_t>(cfg.slots),cfg.snapshot_codec=="delta"}) {
        limits.admission();
        ggml_nexus_set_ram_cap_bytes(cfg.ram_cap_mib > 0 ? uint64_t(cfg.ram_cap_mib) * MiB : 0);
        model=::nexus::next::bridge::load_model(
            std::move(source),entry,limits,device_list,model_load_ms);
        vocab = llama_model_get_vocab(model.get());
        ctx=::nexus::next::bridge::start_context(model.get(),limits,context_init_ms);
        if (cfg.persistent_pool || cfg.hybrid_expert_window_mib) workers.bind(ctx.get(),cfg.threads,cfg.thread_batch,cfg.cpu_stripes=="on" || cfg.cpu_stripes=="adaptive",cfg.profile_cpu);
        workers.configure_weights(cfg.weight_only);
        workers.configure_bands(cfg.decode_policy);
        workers.configure_residual(cfg.residual);
#ifndef NEXUS_REFERENCE
        if (cfg.dense_window_mib) {
            dense_windows=std::make_unique<ExpertWindow>(llama_nexus_expert_source(model.get()),cfg.dense_window_mib*MiB,cfg.dense_policy=="anchor");
            workers.configure_dense_views(dense_windows.get());
        }
        if (cfg.expert_window_mib || cfg.hybrid_expert_window_mib) {
            const int win_mib = cfg.expert_window_mib ? cfg.expert_window_mib : cfg.hybrid_expert_window_mib;
            windows=std::make_unique<ExpertWindow>(llama_nexus_expert_source(model.get()),win_mib*MiB);
            workers.configure_views(windows.get());
        }
#endif
        workers.configure_float(cfg.fp_lane);
        if (cfg.profile_cpu && !workers.profiling()) throw std::runtime_error("cpu_profile_not_available");
        if ((cfg.cpu_stripes=="on" || cfg.cpu_stripes=="adaptive") && !workers.striped()) throw std::runtime_error("cpu_stripes_not_available");
        llama_set_abort_callback(ctx.get(), Limits::abort, &limits);
        batch.reset(llama_batch_ext_init(ctx.get()));
        greedy.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        if (greedy) llama_sampler_chain_add(greedy.get(), llama_sampler_init_greedy());
        memory = llama_get_memory(ctx.get());
        if (!vocab || !batch || !greedy || !memory) throw std::runtime_error("unsupported_runtime");
        can_trim=::nexus::next::v1::history::trim_safe(llama_model_is_recurrent(model.get()),
            llama_model_is_hybrid(model.get()),llama_model_n_layer_swa(model.get()));
        if (config.mtp_draft > 0) {
            mtp.init(model.get(), ctx.get(), vocab, config.mtp_draft,
                     cfg.ctx, cfg.batch, cfg.micro, cfg.threads, cfg.thread_batch,
                     cfg.experts_active, cfg.experts_active_mid,
                     limits.device != nullptr, workers.handle(), Limits::abort, &limits);
        }
        if (config.ram_cap_mib > 0) {
            // Release one-time GPU weight-upload mmap pages (~2.4 GiB) before first prompt!
            trim_ram_force();
#if defined(__linux__) && !defined(NEXUS_REFERENCE)
            llama_nexus_release_mmap_working_set(model.get());
#endif
        }
        limits.check();
    }

    JSON ready() const {
        const auto kv_pages=ctx.pages();
        const auto receipt=::nexus::next::bridge::placement(
            model.get(),ctx.get(),limits.device!=nullptr);
        const auto& buffers=receipt.buffers;
        const auto& layers=receipt.layers;
        const auto gpu_model=receipt.gpu_model;
        const auto gpu_all=receipt.gpu_all;
        const auto gpu_logical=receipt.gpu_logical;
        const auto * tmpl = llama_model_chat_template(model.get(), nullptr);
        const bool qwen4_text_v1 = tmpl && qwen4exp_arch(model.get()) && qwen4_text_template(tmpl);
        return {{"event","ready"},{"flow_protocol",2},{"residual_mode",config.residual},{"weight_only",config.weight_only},{"float_only",config.float_only},{"fp_lane",config.fp_lane},{"persistent_pool",workers.active()},{"cpu_stripes",workers.striped()},{"cpu_transport",config.cpu_stripes},{"profile_cpu",workers.profiling()},{"product",product},{"version",1},{"reuse",config.reuse},
                {"qwen4_text_v1",qwen4_text_v1},
                {"model_load_ms",model_load_ms},{"context_init_ms",context_init_ms},
                {"kv_pages",{{"requested",config.kv_pages},{"mapped_bytes",kv_pages.mapped.count()},
                             {"mapped_buffers",kv_pages.buffers},{"fallback_bytes",kv_pages.fallback.count()},
                             {"no_hugepage_buffers",kv_pages.small_pages},
                             {"scope","ordinary CPU attention KV capacity, not resident memory"}}},
                {"map_policy",config.map_policy=="auto"?"legacy":config.map_policy},{"expert_window_mib",config.expert_window_mib},{"dense_window_mib",config.dense_window_mib},{"dense_policy",config.dense_policy},{"decode_policy",config.decode_policy},
                {"prefill_policy",config.prefill_policy},{"snapshot_codec",config.snapshot_codec},{"checkpoint_decode",config.checkpoint_decode},
                {"vulkan",limits.vk_status()},{"sync_chunk",config.sync_chunk},
                {"backend",limits.device ? JSON(ggml_backend_reg_name(ggml_backend_dev_backend_reg(limits.device))) : JSON("CPU")},
                {"device_description",limits.device ? JSON(ggml_backend_dev_description(limits.device)) : JSON(nullptr)},
                {"greedy",config.top1 ? "graph_top1" : config.stock_greedy ? "stock_chain" : "direct_logits"},
                {"verify_window",config.draft},{"draft_min",config.draft_min},{"rs_window",llama_n_rs_seq(ctx.get())},
                {"host_output_bytes_per_row",config.top1 ? sizeof(llama_token) : sizeof(float)*llama_vocab_n_tokens(vocab)},
                {"threads",llama_n_threads(ctx.get())},{"threads_batch",llama_n_threads_batch(ctx.get())},
                {"n_ctx",llama_n_ctx(ctx.get())},{"requested_ctx",config.ctx},
                {"n_batch",llama_n_batch(ctx.get())},{"n_ubatch",llama_n_ubatch(ctx.get())},
                {"gpu",limits.device ? JSON(ggml_backend_dev_name(limits.device)) : JSON(nullptr)},
                {"gpu_weight_budget_mib",limits.actual_mib-config.experts_mib},{"gpu_model_buffer_bytes",gpu_model},
                {"requested_k_cache",config.k_cache},{"requested_v_cache",config.v_cache},
                {"requested_moe_cache_mib",config.experts_mib},{"split_experts",config.expert_split},
                {"cpu_share_percent",config.cpu_share},{"experts_active",config.experts_active},
                {"experts_active_mid",config.experts_active_mid},{"moe_layer_stride",config.moe_layer_stride},{"hybrid_expert_window_mib",config.hybrid_expert_window_mib},
                {"moe_promote_crf",config.moe_promote_crf},{"ram_cap_mib",config.ram_cap_mib},
                {"gpu_all_buffer_bytes",gpu_all},{"gpu_logical_tensor_bytes",layers.empty() ? JSON(nullptr):JSON(gpu_logical)},
                {"buffers",buffers},{"layers",layers},{"safe_kv_trim",can_trim},{"kv_continue_v1",true},
                {"mtp_enabled",mtp.enabled()},{"mtp_draft",mtp.k_draft()},
                {"ffn_overlap",getenv("NEXUS_DISABLE_FFN_OVERLAP") == nullptr || std::string(getenv("NEXUS_DISABLE_FFN_OVERLAP")) == "0"},
                {"planner","titan_layer_plan"},{"repack",config.repack}};
    }

    JSON observed_cache() const {
        // Only visit tensors participating in an actual state write. This
        // hook enumerates pointers, it does not read/copy the tensor data.
        // Names with auxiliary tags stay separate from ordinary attention.
        JSON hist={{"k",JSON::object()},{"v",JSON::object()},{"other",JSON::object()}};
        for (const auto * t:llama_memory_get_tensors(memory)) {
            const std::string name=ggml_get_name(t);
            const char * kind=name.rfind("cache_k_l",0)==0?"k":name.rfind("cache_v_l",0)==0?"v":"other";
            const std::string type=ggml_type_name(t->type);
            hist[kind][type]=hist[kind].value(type,0)+1;
        }
        return hist;
    }

    JSON handle(const JSON& request,::nexus::next::v1::wire::Parts& stream) {
        ::nexus::next::bridge::SessionBindings<Engine> call{*this,request,stream};
        return call.serve(coordinator);
    }
};

#ifndef NEXUS_REFERENCE
// Check a real Vulkan buffer lifetime and transfer without loading weights.
// The deliberately oversized request tests the pre-driver cap only.
int probe_vulkan(const std::string & name) {
    Backend backend;
    Config c;
    c.device = name;
    c.gpu_mib = 1;
    c.gpu_free_mib = c.scratch_mib = 0;
    c.vk_local_mib = 64;
    c.vk_memory = "local";
    c.vk_queue = "compute";
    c.vk_nodes = 17;
    Limits limits(c);
    limits.admission();
    auto * type = ggml_backend_dev_buffer_type(limits.device);
    if (!type) throw std::runtime_error("vk_buffer_type_missing");
    JSON result{{"event","vulkan_probe"},{"description",ggml_backend_dev_description(limits.device)},
                {"device",name},{"before",limits.vk_status()}};
    using Buffer = std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)>;
    auto allocate = [type](size_t size) {
        return Buffer(ggml_backend_buft_alloc_buffer(type,size),ggml_backend_buffer_free);
    };
    {
        auto buffer = allocate(MiB);
        if (!buffer) throw std::runtime_error("vk_small_buffer_failed");
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({65536,nullptr,true}),ggml_free);
        if (!ctx) throw std::runtime_error("vk_probe_context_failed");
        auto * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4096);
        if (ggml_backend_tensor_alloc(buffer.get(), t, ggml_backend_buffer_get_base(buffer.get())) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("vk_probe_tensor_failed");
        std::vector<uint32_t> input(4096), output(4096);
        for (size_t i=0;i<input.size();++i) input[i]=uint32_t(i)*2654435761u;
        ggml_backend_tensor_set(t,input.data(),0,ggml_nbytes(t));
        ggml_backend_tensor_get(t,output.data(),0,ggml_nbytes(t));
        if (input != output) throw std::runtime_error("vk_probe_data_mismatch");
        result["roundtrip_bytes"] = ggml_nbytes(t);
        result["live"] = limits.vk_status();
        if (allocate(65*MiB)) throw std::runtime_error("vk_limit_bypassed");
    }
    const auto after = limits.vk_status();
    if (after.is_null() || after.at("nodes_per_submit") != 17 || after.at("async_transfer").get<bool>() ||
            after.at("peak_local_bytes").get<uint64_t>() > 64*MiB) throw std::runtime_error("vk_policy_mismatch");
    uint64_t rejected=0,freed=0;
    for (const auto & heap : after.at("heaps")) {
        rejected += heap.at("rejections").get<uint64_t>();
        freed += heap.at("frees").get<uint64_t>();
    }
    if (!rejected || !freed || !allocate(MiB)) throw std::runtime_error("vk_rollback_failed");
    result["after"] = limits.vk_status();
    result["recovered"] = true;
    emit(result);
    return 0;
}
#endif

// Bound memory even for a missing delimiter. Drain an oversized line and keep
// the following JSON request aligned. stdout is reserved for JSONL only.
int run(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--list-devices") {
        Backend backend;
        JSON devices = JSON::array();
        for (size_t i=0; i<ggml_backend_dev_count(); ++i) {
            const auto d = ggml_backend_dev_get(i);
            const auto reg = ggml_backend_dev_backend_reg(d);
            size_t free=0, total=0;
            ggml_backend_dev_memory(d,&free,&total);
            devices.push_back({{"name",ggml_backend_dev_name(d)},{"backend",ggml_backend_reg_name(reg)},
                {"description",ggml_backend_dev_description(d)},{"free",free},{"total",total},
                {"vulkan_control_v1",ggml_backend_reg_get_proc_address(reg,"ggml_nexus_vk_configure_v1")!=nullptr}});
        }
        emit({{"event","devices"},{"devices",devices}});
        return 0;
    }
#ifndef NEXUS_REFERENCE
    if (argc==2 && std::string(argv[1])=="--list-variants") {
        emit(dispatch::Registry::standard().list()); return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--probe-vulkan") return probe_vulkan(argv[2]);
#endif
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << product << " 1 (JSONL v1)\n";
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << product << " --model FILE.gguf [options]\n"
            "One local worker. One JSON request per line on stdin; UTF-8 JSONL on stdout.\n"
            "  --list-devices | --device Vulkan0 --gpu-mib N | --sync-chunk\n"
            "  --threads N --threads-batch N --ctx N --batch N --ubatch N\n"
            "  --gpu-mib N --gpu-reserve-mib N --scratch-mib N --ram-reserve-mib N --working-mib N\n"
            "  --verify-window N --draft-min N (target-model verification)\n"
#ifndef NEXUS_REFERENCE
            "  --auto | --variant auto|manual|generic|qwen|qwen4|llama|gpt|gemma|phi|moe|state\n"
            "  --list-variants | --model FILE --diagnose [--variant NAME] | --persistent-pool\n"
            "  --prefill-ring auto|0..4 (strict CPU: adaptive, 0 legacy, 1 serial, 2..4 staged)\n"
            "  --map-policy auto|legacy|demand (demand skips bulk GGUF prefetch)\n"
            "  --dense-window-mib N (CPU encoded matrix views; requires --keep-weights)\n"
            "  --residual baseline|lean|repair (opt-in split SwiGLU approximation; --keep-weights)\n"
            "  --expert-window-mib N (bounded CPU expert views, not total working set; --keep-weights)\n"
            "  --profile-cpu (diagnostics only; not for speed claims)\n"
            "  --keep-weights (original GGUF, F32 activations/KV, CPU only)\n"
            "  --kv-pages auto|demand|eager (CPU attention KV, requires --keep-weights for demand)\n"
            "  --weight-only off|reference|fused (fused = --keep-weights)\n"
            "  --float-only --k-cache f32 --v-cache f32  (reject integer/converted weight profiles)\n"
            "  --fp-lane auto|stock|fused|prefetch (F16 weights x F32 activation, F32 sum)\n"
            "  --cpu-stripes auto|on|off|adaptive (CPU row transport)\n"
            "  --graph-top1 (native CPU/Vulkan row argmax)\n"
#endif
            "  --k-cache f16|q8_0|q4_0 --v-cache f16|q8_0|q4_0 --no-repack --stock-greedy\n"
            "  --prefill-policy auto|native|stride (preserve native batch or split at snapshot grid)\n"
            "  --snapshot-codec raw|delta --checkpoint-decode (also capture generation)\n"
            "  --answers-mib N --snapshots-mib N --slots N --stride N --no-reuse --cancel-file PATH\n"
#ifdef NEXUS_REFERENCE
            "  --gpu-layers N  (reference requires explicit placement, no weight cap)\n";
#else
            "  --probe-vulkan Vulkan0 (test with no GGUF)\n"
            "  --vk-local-mib N --vk-host-mib N --vk-memory auto|local|mapped\n"
            "  --vk-queue auto|compute|transfer --vk-nodes N --vk-tile-head\n"
            "  --split-experts --moe-cache-mib N --cpu-share-percent N (Qwen4Exp only)\n"
            "  --experts-active N --experts-active-mid N --hybrid-expert-window-mib N\n"
            "  --moe-promote-crf F --ram-cap-mib N (sparse MoE + bounded RAM views)\n";
#endif
        return 0;
    }
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    const auto start = Clock::now();
    auto config = parse(argc,argv);
    Backend backend;
    JSON selection=nullptr;
    ::nexus::next::v1::ModelSource source;
    auto entry=::nexus::next::v1::Entry::manual_path;
#ifndef NEXUS_REFERENCE
    if (config.diagnose || config.variant!="manual" || config.float_only || config.weight_only!="off" || config.fp_lane!="auto") {
        if (config.variant=="manual") config.variant="auto";
        source=::nexus::next::bridge::open_model(config.model);
        entry=::nexus::next::v1::Entry::inspected;
        const auto inspected=::nexus::next::bridge::inspect_model<dispatch::Model>(source);
        selection=dispatch::apply(config,inspected,dispatch::devices());
        if (config.diagnose) {
            emit({{"event","diagnosis"},{"selection",selection}});
            return 0;
        }
    }
#endif
    Engine engine(config,std::move(source),entry);
    auto info = engine.ready();
    info["selection"]=std::move(selection);
    info["startup_ms"] = ms(start);
    emit(info);
    ::nexus::next::bridge::native_worker(*std::cin.rdbuf(),*std::cout.rdbuf(),engine);
    return 0;
}
} // namespace nx

#if defined(_WIN32) && defined(_MSC_VER)
int wmain(int argc, wchar_t ** args) {
    try {
        std::vector<std::string> utf8;
        std::vector<char *> argv;
        utf8.reserve(argc);
        for (int i=0; i<argc; ++i) {
            auto path = std::filesystem::path(args[i]).u8string();
            utf8.emplace_back(reinterpret_cast<const char *>(path.data()),path.size());
            argv.push_back(utf8.back().data());
        }
        argv.push_back(nullptr);
        return nx::run(argc,argv.data());
    }
#else
int main(int argc, char ** argv) {
    try { return nx::run(argc,argv); }
#endif
    catch (::nexus::next::v1::wire::Closed) {return 2;}
    catch (const std::exception& exc) {
        try {nx::emit({{"event","fatal"},{"reason",exc.what()}});}
        catch (...) {return 2;}
        return 2;
    }
}

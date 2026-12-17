#pragma once

#include "policy.hpp"
#include <ggml-backend.h>
#include <ggml-nexus-vk.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace nx {
using JSON = nlohmann::json;
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Config {
    std::string variant = "manual", cpu_stripes = "auto";
    std::string map_policy = "auto";
    int expert_window_mib = 0;
    int dense_window_mib = 0;
    std::string dense_policy = "legacy";
    std::string decode_policy = "legacy";
    int prefill_ring = 0;
    bool profile_cpu = false, float_only = false;
    std::string fp_lane = "auto";
    std::string weight_only = "off";
    std::string residual = "baseline";
    std::string kv_pages = "auto";
    bool diagnose = false, threads_explicit = false, persistent_pool = false;
    std::string model, cancel, device, vk_memory = "auto", vk_queue = "auto";
    int vk_local_mib = 0, vk_host_mib = 0, vk_nodes = 0;
    bool sync_chunk = false;
    bool checkpoint_decode = false;
    std::string prefill_policy = "auto";
    bool top1 = false, vk_tile_head = false;
    int draft = 0, draft_min = 4, mtp_draft = 0;
    std::string snapshot_codec = "raw";
    bool needs_vulkan() const {
        return vk_tile_head || vk_local_mib || vk_host_mib || vk_nodes || vk_memory != "auto" || vk_queue != "auto";
    }
    int ctx = 2048, batch = 64, micro = 32, threads = 4, thread_batch = 4;
    int gpu_mib = 0, gpu_layers = -1, gpu_free_mib = 2048, scratch_mib = 1024;
    int ram_free_mib = 0, working_mib = 0;
    int answers_mib = 8, states_mib = 0, slots = 3, stride = 128;
    bool reuse = true, repack = true, expert_split = false, stock_greedy = false;
    int experts_mib = 0, cpu_share = 0, experts_active = 0, experts_active_mid = 0, moe_layer_stride = 0, ram_cap_mib = 0, hybrid_expert_window_mib = 0;
    float moe_promote_crf = 0.0f;
    std::string k_cache = "f16", v_cache = "f16";
};

inline int number(const std::string & v, int lo, int hi) {
    size_t n = 0;
    const auto x = std::stoll(v, &n);
    if (n != v.length() || x < lo || x > hi) throw std::invalid_argument("out_of_range");
    return static_cast<int>(x);
}
inline Config parse(int argc, char ** argv) {
    Config c;
    bool k_explicit=false,v_explicit=false;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--diagnose") { c.diagnose=true; continue; }
        if (flag == "--auto") { c.variant="auto"; continue; }
        if (flag == "--keep-weights") { c.weight_only="fused"; continue; }
        if (flag == "--float-only") { c.float_only=true; continue; }
        if (flag == "--profile-cpu") { c.profile_cpu=true; c.persistent_pool=true; continue; }
        if (flag == "--persistent-pool") { c.persistent_pool=true; continue; }
        if (flag == "--checkpoint-decode") { c.checkpoint_decode = true; continue; }
        if (flag == "--sync-chunk") { c.sync_chunk = true; continue; }
        if (flag == "--vk-tile-head") { c.vk_tile_head=true; continue; }
        if (flag == "--graph-top1") { c.top1 = true; continue; }
        if (flag == "--stock-greedy") { c.stock_greedy = true; continue; }
        if (flag == "--split-experts") { c.expert_split = true; continue; }
        if (flag == "--no-reuse") { c.reuse = false; continue; }
        if (flag == "--no-repack") { c.repack = false; continue; }
        if (++i >= argc) throw std::invalid_argument("missing_option_value");
        const std::string value = argv[i];
        if (flag == "--model") c.model = value;
        else if (flag == "--map-policy") c.map_policy=value;
        else if (flag == "--prefill-ring") c.prefill_ring=value=="auto"?-1:number(value,0,4);
        else if (flag == "--expert-window-mib") c.expert_window_mib=number(value,0,1048576);
        else if (flag == "--dense-window-mib") c.dense_window_mib=number(value,0,1048576);
        else if (flag == "--decode-policy") c.decode_policy=value;
        else if (flag == "--dense-policy") c.dense_policy=value;
        else if (flag == "--residual") c.residual=value;
        else if (flag == "--weight-only") c.weight_only=value;
        else if (flag == "--kv-pages") c.kv_pages=value;
        else if (flag == "--fp-lane") c.fp_lane=value;
        else if (flag == "--cpu-stripes") c.cpu_stripes=value;
        else if (flag == "--variant") c.variant=value;
        else if (flag == "--cancel-file") c.cancel = value;
        else if (flag == "--device") c.device = value;
        else if (flag == "--vk-local-mib") c.vk_local_mib = number(value, 0, 1048576);
        else if (flag == "--vk-host-mib") c.vk_host_mib = number(value, 0, 1048576);
        else if (flag == "--vk-memory") c.vk_memory = value;
        else if (flag == "--vk-queue") c.vk_queue = value;
        else if (flag == "--vk-nodes") c.vk_nodes = number(value, 0, 65536);
        else if (flag == "--verify-window") c.draft = number(value, 0, 31);
        else if (flag == "--draft-min") c.draft_min = number(value, 2, 16);
        else if (flag == "--mtp-draft") c.mtp_draft = number(value, 0, 8);
        else if (flag == "--threads") { c.threads = number(value, 1, 512); c.threads_explicit=true; }
        else if (flag == "--threads-batch") c.thread_batch = number(value, 1, 512);
        else if (flag == "--ctx") c.ctx = number(value, 64, 1048576);
        else if (flag == "--batch") c.batch = number(value, 1, 65536);
        else if (flag == "--ubatch") c.micro = number(value, 1, 65536);
        else if (flag == "--moe-cache-mib") c.experts_mib = number(value, 0, 1048576);
        else if (flag == "--cpu-share-percent") c.cpu_share = number(value, 0, 100);
        else if (flag == "--experts-active") c.experts_active = number(value, 0, 256);
        else if (flag == "--experts-active-mid") c.experts_active_mid = number(value, 0, 256);
        else if (flag == "--moe-layer-stride") c.moe_layer_stride = number(value, 0, 64);
        else if (flag == "--hybrid-expert-window-mib") c.hybrid_expert_window_mib = number(value, 0, 1048576);
        else if (flag == "--moe-promote-crf") {
            size_t n = 0;
            const float x = std::stof(value, &n);
            if (n != value.length() || x < 0.0f || x > 1000.0f) throw std::invalid_argument("out_of_range");
            c.moe_promote_crf = x;
        }
        else if (flag == "--ram-cap-mib") c.ram_cap_mib = number(value, 0, 1048576);
        else if (flag == "--k-cache") { c.k_cache = value;k_explicit=true; }
        else if (flag == "--v-cache") { c.v_cache = value;v_explicit=true; }
        else if (flag == "--gpu-mib") c.gpu_mib = number(value, 0, 1048576);
        else if (flag == "--gpu-layers") c.gpu_layers = number(value, 0, 4096);
        else if (flag == "--gpu-reserve-mib") c.gpu_free_mib = number(value, 0, 1048576);
        else if (flag == "--scratch-mib") c.scratch_mib = number(value, 0, 1048576);
        else if (flag == "--ram-reserve-mib") c.ram_free_mib = number(value, 0, 1048576);
        else if (flag == "--working-mib") c.working_mib = number(value, 0, 1048576);
        else if (flag == "--answers-mib") c.answers_mib = number(value, 0, 4096);
        else if (flag == "--snapshots-mib") c.states_mib = number(value, 0, 4096);
        else if (flag == "--prefill-policy") c.prefill_policy=value;
        else if (flag == "--snapshot-codec") c.snapshot_codec = value;
        else if (flag == "--slots") c.slots = number(value, 1, 8192);
        else if (flag == "--stride") c.stride = number(value, 1, 262144);
        else throw std::invalid_argument("unknown_option:" + flag);
    }
    if (c.model.empty() || !std::filesystem::is_regular_file(std::filesystem::u8path(c.model))) {
        throw std::invalid_argument("model_not_found");
    }
    if (c.kv_pages!="auto" && c.kv_pages!="demand" && c.kv_pages!="eager")
        throw std::invalid_argument("invalid_kv_page_policy");
    if (c.kv_pages=="demand" && c.weight_only=="off")
        throw std::invalid_argument("kv_demand_requires_keep_weights");
    if (c.cpu_stripes!="auto" && c.cpu_stripes!="on" && c.cpu_stripes!="off" && c.cpu_stripes!="adaptive")
        throw std::invalid_argument("invalid_stripe_policy");
    if (c.cpu_stripes=="adaptive" && (c.gpu_mib || c.draft))
        throw std::invalid_argument("adaptive_transport_requires_single_token_cpu");
    if (c.cpu_stripes=="on" || c.cpu_stripes=="adaptive") c.persistent_pool=true;
    if (c.prefill_policy!="auto" && c.prefill_policy!="native" && c.prefill_policy!="stride")
        throw std::invalid_argument("invalid_prefill_policy");
    if (c.prefill_policy=="auto") c.prefill_policy=(c.variant=="manual" && !c.diagnose)?"stride":"native";
    if (c.snapshot_codec != "raw" && c.snapshot_codec != "delta") throw std::invalid_argument("invalid_snapshot_codec");
    if (c.snapshot_codec == "raw" && c.slots > 64) throw std::invalid_argument("raw_slot_limit");
    if (!c.gpu_mib && (!c.device.empty() || c.needs_vulkan())) throw std::invalid_argument("device_requires_gpu_budget");
    if (c.vk_memory != "auto" && c.vk_memory != "local" && c.vk_memory != "mapped") throw std::invalid_argument("invalid_vk_memory");
    if (c.vk_queue != "auto" && c.vk_queue != "compute" && c.vk_queue != "transfer") throw std::invalid_argument("invalid_vk_queue");
    if (c.draft >= c.micro || c.mtp_draft >= c.micro) throw std::invalid_argument("verify_window_exceeds_ubatch");
    if ((c.draft || c.mtp_draft) && c.checkpoint_decode) throw std::invalid_argument("draft_conflicts_with_decode_checkpoints");
    if (c.top1 && c.stock_greedy) throw std::invalid_argument("incompatible_samplers");
    if (c.batch > c.ctx || c.micro > c.batch) throw std::invalid_argument("invalid_batch_geometry");
    if (c.expert_split && !c.gpu_mib) throw std::invalid_argument("split_requires_gpu");
    if (c.experts_mib && (!c.expert_split || c.experts_mib >= c.gpu_mib)) throw std::invalid_argument("invalid_expert_cache");
    if (c.cpu_share && !c.experts_mib) throw std::invalid_argument("cpu_share_requires_expert_cache");
    if (c.fp_lane!="auto" && c.fp_lane!="stock" && c.fp_lane!="fused" && c.fp_lane!="prefetch")
        throw std::invalid_argument("invalid_float_lane");
    if (c.map_policy!="auto" && c.map_policy!="legacy" && c.map_policy!="demand")
        throw std::invalid_argument("invalid_map_policy");
    if (c.expert_window_mib && (c.weight_only=="off" || c.map_policy=="legacy" ||
        (c.working_mib && c.expert_window_mib>=c.working_mib)))
        throw std::invalid_argument("expert_window_requires_strict_demand_and_headroom");
    if (c.decode_policy!="legacy" && (c.decode_policy!="bands" || c.weight_only!="fused"))
        throw std::invalid_argument("invalid_decode_policy_or_not_fused");
    if (c.dense_policy!="legacy" && (c.dense_policy!="anchor" || !c.dense_window_mib))
        throw std::invalid_argument("invalid_dense_policy_or_missing_window");
    if (c.dense_window_mib && (c.weight_only=="off" || c.map_policy=="legacy" ||
        (c.working_mib && c.dense_window_mib+c.expert_window_mib>=c.working_mib)))
        throw std::invalid_argument("dense_window_requires_strict_demand_and_headroom");
    if (c.weight_only!="off" && c.weight_only!="reference" && c.weight_only!="fused")
        throw std::invalid_argument("invalid_weight_only_mode");
    if (c.residual!="baseline" && c.residual!="lean" && c.residual!="repair")
        throw std::invalid_argument("invalid_residual_mode");
    if (c.residual!="baseline" && c.weight_only!="fused")
        throw std::invalid_argument("residual_requires_fused_weight_only");
    if (c.prefill_ring && c.weight_only=="off") throw std::invalid_argument("prefill_ring_requires_weight_only");
    if (c.weight_only!="off") {
        if (c.float_only || c.gpu_mib || c.gpu_layers>=0 || c.draft ||
            c.cpu_stripes=="adaptive" || c.cpu_stripes=="on" || c.fp_lane!="auto")
            throw std::invalid_argument("weight_only_requires_native_cpu");
        if ((k_explicit && c.k_cache!="f32") || (v_explicit && c.v_cache!="f32"))
            throw std::invalid_argument("weight_only_requires_f32_kv");
        c.k_cache=c.v_cache="f32";
        c.cpu_stripes="off"; c.persistent_pool=true; c.repack=false;
    }
    if (c.float_only && !k_explicit) c.k_cache="f32";
    if (c.float_only && !v_explicit) c.v_cache="f32";
    if (c.float_only && (c.k_cache!="f32" || c.v_cache!="f32"))
        throw std::invalid_argument("float_only_requires_f32_kv");
    if ((c.k_cache=="f32")!=(c.v_cache=="f32")) throw std::invalid_argument("use_paired_f32_kv");
    for (const auto & t : {c.k_cache, c.v_cache}) {
        if (t != "f32" && t != "f16" && t != "q8_0" && t != "q4_0") throw std::invalid_argument("invalid_kv_type");
    }
#ifdef NEXUS_REFERENCE
    if (c.map_policy!="auto") throw std::invalid_argument("reference_has_no_map_policy");
    if (c.weight_only!="off") throw std::invalid_argument("reference_has_no_weight_only_policy");
    if (c.float_only || (c.fp_lane!="auto" && c.fp_lane!="stock"))
        throw std::invalid_argument("reference_has_no_float_policy");
    if (c.profile_cpu) throw std::invalid_argument("reference_has_no_probe");
    if (c.cpu_stripes=="on" || c.cpu_stripes=="adaptive") throw std::invalid_argument("reference_has_no_stripes");
    if (c.diagnose || c.variant!="manual") throw std::invalid_argument("reference_has_no_selector");
    if (c.expert_split) throw std::invalid_argument("reference_has_no_dense_first_policy");
    if (c.top1) throw std::invalid_argument("reference_has_no_graph_top1");
    c.stock_greedy = true;
    if (c.gpu_mib && c.gpu_layers <= 0) throw std::invalid_argument("reference_requires_explicit_gpu_layers");
#endif
    if (!c.reuse) c.answers_mib = c.states_mib = 0;
    return c;
}

struct Host {
    uint64_t rss = 0, available = 0, peak = 0, private_bytes = 0;
};

#if defined(__linux__)
inline uint64_t linux_bytes(const char * path, const char * label) {
    std::ifstream input(path);
    std::string key;
    uint64_t value = 0;
    while (input >> key) {
        if (key == label) {
            if (input >> value) return value * 1024;
            break;
        }
        input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
}
#endif
inline Host host_snapshot() {
    Host now;
#ifdef _WIN32
    MEMORYSTATUSEX h = {};
    h.dwLength = sizeof(h);
    if (GlobalMemoryStatusEx(&h)) now.available = h.ullAvailPhys;
    PROCESS_MEMORY_COUNTERS_EX p = {};
    p.cb = sizeof(p);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&p), sizeof(p))) {
        now.rss = p.WorkingSetSize;
        now.peak = p.PeakWorkingSetSize;
        now.private_bytes = p.PrivateUsage;
    }
#elif defined(__linux__)
    now.rss = linux_bytes("/proc/self/status", "VmRSS:");
    now.peak = linux_bytes("/proc/self/status", "VmHWM:");
    now.private_bytes = linux_bytes("/proc/self/status", "RssAnon:");
    now.available = linux_bytes("/proc/meminfo", "MemAvailable:");
#endif
    return now;
}

inline bool exceeds_ram_cap(int ram_cap_mib) {
    if (ram_cap_mib <= 0) return false;
    return host_snapshot().rss > uint64_t(ram_cap_mib) * MiB;
}

inline void trim_ram_force() {
#ifdef _WIN32
    SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1));
#endif
}

inline void trim_ram_after_turn(int ram_cap_mib) {
    if (!exceeds_ram_cap(ram_cap_mib)) return;
    trim_ram_force();
}

struct Limits {
    Config cfg;
    ggml_backend_dev_t device = nullptr;
    int actual_mib = 0;
    nxvk_read_v1 vk_read = nullptr;
    nxvk_head_control_v1 head_control = nullptr;
    bool vk_rejected() const {
        nxvk_usage_v1 s{};
        if (!vk_read || !vk_read(device, &s)) return false;
        for (const auto & heap : s.heaps) if (heap.rejections) return true;
        return false;
    }
    JSON vk_status() const {
        if (!vk_read) return nullptr;
        nxvk_usage_v1 s{};
        if (!vk_read(device, &s)) return nullptr;
        nxvk_head_v1 head{};
        if (head_control) head_control(device,0,&head);
        JSON heaps = JSON::array();
        for (size_t i=0; i<16; ++i) {
            const auto & h = s.heaps[i];
            if (h.allocations || h.rejections) heaps.push_back({{"heap",i},{"local",bool(h.device_local)},
                {"memory_type_mask",h.memory_types},{"allocations",h.allocations},{"frees",h.frees},
                {"rejections",h.rejections},{"live_bytes",h.live},{"peak_bytes",h.peak}});
        }
        using Width=uint32_t(*)(ggml_backend_dev_t);
        const auto width=reinterpret_cast<Width>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device),"ggml_nexus_vk_top1_width_v1"));
        return {{"large_vocab_top1_workgroup",width?width(device):0},{"max_storage_buffer_range",head.max_storage_range},{"head_output_limit",head.output_rows},
            {"head_tiled_matrices",head.tiled_matrices},{"head_tiles",head.tiles},{"heaps",heaps},{"local_bytes",s.live[1]},{"peak_local_bytes",s.peak[1]},
            {"nonlocal_bytes",s.live[0]},{"peak_nonlocal_bytes",s.peak[0]},
            {"local_limit_bytes",cfg.vk_local_mib*MiB},{"nonlocal_limit_bytes",cfg.vk_host_mib*MiB},
            {"memory_class",cfg.vk_memory},{"requested_copy_queue",cfg.vk_queue},
            {"compute_family",s.compute_family},{"transfer_family",s.transfer_family},
            {"single_queue",bool(s.single_queue)},{"async_transfer",bool(s.async_transfer)},
            {"compute_submits",s.compute_submits},{"transfer_submits",s.transfer_submits},
            {"nodes_per_submit",s.submit_nodes},{"memory_budget_ext",bool(s.memory_budget_ext)}};
    }
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<int> stopping{0};
    std::atomic<int64_t> next_file_check{0};
    std::string failure;
    explicit Limits(Config c) : cfg(std::move(c)) {}
    void start(int timeout_ms) {
        stopping.store(0);
        next_file_check.store(0);
        failure.clear();
        deadline = timeout_ms > 0 ? Clock::now() + std::chrono::milliseconds(timeout_ms) : Clock::time_point::max();
    }
    static bool abort(void * arg) noexcept {
        auto & self = *static_cast<Limits *>(arg);
        if (self.stopping.load()) return true;
        const auto now = Clock::now();
        if (now >= self.deadline) self.stopping.store(1);
        if (!self.cfg.cancel.empty()) {
            auto t = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
            auto next = self.next_file_check.load();
            if (t >= next && self.next_file_check.compare_exchange_strong(next, t+10)) {
                try {
                    std::error_code ec;
                    if (std::filesystem::exists(std::filesystem::u8path(self.cfg.cancel), ec)) self.stopping.store(2);
                    if (ec) self.stopping.store(3);
                } catch (...) { self.stopping.store(3); }
            }
        }
        return self.stopping.load() != 0;
    }
    void control() {
        if (!abort(this)) return;
        const int reason = stopping.load();
        throw std::runtime_error(reason == 1 ? "deadline" : reason == 2 ? "cancelled" : "cancel_channel_error");
    }
    uint64_t gpu_free() const {
        if (!device) return 0;
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(device, &free, &total);
        return total && free <= total ? free : 0;
    }
    void admission() {
        if (cfg.gpu_mib) {
            device = cfg.device.empty() ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)
                                        : ggml_backend_dev_by_name(cfg.device.c_str());
            if (!device || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU)
                throw std::runtime_error("gpu_unavailable");
            const auto reg = ggml_backend_dev_backend_reg(device);
            const auto setup = reinterpret_cast<nxvk_configure_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_vk_configure_v1"));
            vk_read = reinterpret_cast<nxvk_read_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_vk_read_v1"));
            if (setup && vk_read) {
                nxvk_policy_v1 policy{};
                policy.local_limit = cfg.vk_local_mib*MiB;
                policy.nonlocal_limit = cfg.vk_host_mib*MiB;
                policy.memory = cfg.vk_memory=="local" ? NXVK_LOCAL : cfg.vk_memory=="mapped" ? NXVK_MAPPED_LOCAL : NXVK_AUTO;
                policy.queue = cfg.vk_queue=="compute" ? NXVK_COMPUTE : cfg.vk_queue=="transfer" ? NXVK_TRANSFER : NXVK_DEFAULT;
                policy.submit_nodes = cfg.vk_nodes;
                if (!setup(device,&policy)) throw std::runtime_error("vulkan_policy_too_late");
                head_control = reinterpret_cast<nxvk_head_control_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_vk_head_v1"));
                nxvk_head_v1 head{};
                if (cfg.vk_tile_head && (!head_control || !head_control(device,unsigned(cfg.draft+1),&head)))
                    throw std::runtime_error("vulkan_head_policy_unavailable");
            } else if (cfg.needs_vulkan()) throw std::runtime_error("vulkan_policy_unavailable");
            actual_mib = int(safe_cap(cfg.gpu_mib, gpu_free()/MiB, cfg.gpu_free_mib, cfg.scratch_mib));
            if (actual_mib <= cfg.experts_mib) throw std::runtime_error("gpu_admission");
        }
        check();
    }
    void check() {
        control();
        if (cfg.ram_free_mib || cfg.working_mib) {
            auto h = host_snapshot();
            if (cfg.ram_free_mib && h.available < cfg.ram_free_mib * MiB) throw std::runtime_error("low_host_memory");
            if (cfg.working_mib && (!h.rss || h.rss > cfg.working_mib * MiB)) throw std::runtime_error("working_set_limit");
        }
        if (device && gpu_free() < cfg.gpu_free_mib * MiB) throw std::runtime_error("low_gpu_memory");
    }
    static bool progress(float, void * arg) {
        auto & self = *static_cast<Limits *>(arg);
        try { self.check(); return true; }
        catch (const std::exception & exc) { self.failure = exc.what(); return false; }
    }
};
} // namespace nx

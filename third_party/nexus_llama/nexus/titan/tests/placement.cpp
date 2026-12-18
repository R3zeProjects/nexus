// A single C++23 consumer object is linked to three CPU provider pairs.
#include "nexus-integration.h"
#include "nexus-offload.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <memory>

namespace {
struct Runtime {
    Runtime() { ggml_backend_load_all(); llama_backend_init(); }
    ~Runtime() { llama_backend_free(); }
};

bool load(const char *file, int tier, int cap) {
    nexus_config config{};
    config.total_layers = 2;
    config.strategy = NEXUS_STRATEGY_BALANCED;
    config.vram_budget_gb = tier == 0 ? 1.F : 0.F;
    config.ram_budget_gb = tier == 1 ? 1.F : 0.F;
    config.nvme_budget_gb = tier == 2 ? 1.F : 0.F;
    using Context = std::unique_ptr<nexus_context_t, decltype(&nexus_free)>;
    Context owner{nexus_init(&config), nexus_free};
    auto params = llama_model_default_params();
    ggml_backend_dev_t cpu[] = {nullptr, nullptr};
    params.devices = cpu;
    params.n_gpu_layers = 0;
    params.nexus_vram_mib = cap;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    if (!owner || nexus_integration_bind(owner.get(), &params.nexus_placement_callback,
                                         &params.nexus_placement_context) != 0) return false;
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    Model model{llama_model_load_from_file(file, params), llama_model_free};
    if (!model || model->n_gpu_layers() != 0 || llama_model_n_devices(model.get()) != 0) return false;

    const auto *body = nexus_get_layer(owner.get(), 0);
    const auto *head = nexus_get_layer(owner.get(), 1);
    if (!body || !head || body->size_bytes != 115200 || head->size_bytes != 33536 ||
        body->device != tier || head->device != tier) return false;
    const auto counters = nexus_get_memory_stats(owner.get());
    constexpr float charge = (115200 + 33536) * 0x1p-30F;
    return counters.vram_used_gb == (tier == 0 ? charge : 0.F) &&
           counters.ram_used_gb == (tier == 1 ? charge : 0.F);
}
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    Runtime runtime;
    for (int cap : {0, 1}) {
        for (int tier : {0, 1, 2}) {
            if (!load(argv[1], tier, cap)) return 1;
            std::printf("cap=%d tier=%d rows=0:115200,1:33536 actual=CPU\n", cap, tier);
        }
    }
    return 0;
}

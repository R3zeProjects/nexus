// Independent test only: linked against Hero v0.7.4 CPU ggml, not titan_native.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <cstdio>

int main() {
    constexpr std::int64_t width = 2048, streams = 4;
    constexpr std::size_t elems = std::size_t(width * streams);
    constexpr std::size_t bytes = elems * sizeof(float);
    constexpr float eps = 1.0e-6f;

    ggml_init_params params{};
    params.mem_size = 8U << 20;
    auto* ctx = ggml_init(params);
    if (!ctx) return 3;

    auto* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, streams, 1);
    auto* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, streams);
    if (std::fread(x->data, 1, bytes, stdin) != bytes ||
        std::fread(w->data, 1, bytes, stdin) != bytes ||
        std::fgetc(stdin) != EOF || std::ferror(stdin)) {
        ggml_free(ctx);
        return 2;
    }

    // Exact qwen4exp.cpp build_hc_mix line 376-377:
    auto* xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
    xn = ggml_reshape_2d(ctx, xn, width * streams, 1);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, xn);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS ||
        xn->type != GGML_TYPE_F32 || !ggml_is_contiguous(xn) ||
        ggml_nbytes(xn) != bytes) {
        ggml_free(ctx);
        return 3;
    }

    const auto sent = std::fwrite(xn->data, 1, bytes, stdout);
    const bool ok = sent == bytes && std::fflush(stdout) == 0;
    ggml_free(ctx);
    return ok ? 0 : 4;
}

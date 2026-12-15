// Independent test only: linked against Hero v0.7.4 CPU ggml, not titan_native.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <cstdio>

int main() {
    constexpr std::int64_t width = 2048, streams = 4;
    constexpr std::size_t res_bytes = std::size_t(width * streams) * sizeof(float);
    constexpr std::size_t blk_bytes = std::size_t(width) * sizeof(float);
    constexpr std::size_t inj_bytes = std::size_t(streams) * sizeof(float);

    ggml_init_params params{};
    params.mem_size = 8U << 20;
    auto* ctx = ggml_init(params);
    if (!ctx) return 3;

    auto* residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, streams, 1);
    auto* block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto* inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, streams, 1);
    if (std::fread(residual->data, 1, res_bytes, stdin) != res_bytes ||
        std::fread(block_out->data, 1, blk_bytes, stdin) != blk_bytes ||
        std::fread(inject->data, 1, inj_bytes, stdin) != inj_bytes ||
        std::fgetc(stdin) != EOF || std::ferror(stdin)) {
        ggml_free(ctx);
        return 2;
    }

    // Exact qwen4exp.cpp build_hc_combine lines 440-455:
    auto* w = ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f);
    w = ggml_reshape_3d(ctx, w, 1, streams, 1);
    auto* b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, block_out, width, 1, 1), width, streams, 1, 1);
    auto* cur = ggml_add(ctx, residual, ggml_mul(ctx, b, w));

    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, cur);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) ||
        ggml_nbytes(cur) != res_bytes) {
        ggml_free(ctx);
        return 3;
    }
    const auto sent = std::fwrite(cur->data, 1, res_bytes, stdout);
    const bool ok = sent == res_bytes && std::fflush(stdout) == 0;
    ggml_free(ctx);
    return ok ? 0 : 4;
}

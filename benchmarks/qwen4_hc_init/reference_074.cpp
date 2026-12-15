// Independent test only: linked against Hero v0.7.4 CPU ggml, not titan_native.
#include "ggml.h"
#include "ggml-cpu.h"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <string_view>

int main(int argc,char** argv) {
    constexpr std::int64_t width=2048, streams=4;
    if (argc!=3) return 2;
    const auto parse=[](std::string_view s,std::int32_t& n) {
        const auto end=s.data()+s.size();
        const auto [p,e]=std::from_chars(s.data(),end,n);
        return e==std::errc{} && p==end;
    };
    std::int32_t rows{},token{};
    if (!parse(argv[1],rows) || !parse(argv[2],token) || rows<1 || rows>32 || token<0 || token>=rows)
        return 2;

    ggml_init_params params{};
    params.mem_size=4U<<20;
    auto* ctx=ggml_init(params);
    if (!ctx) return 3;
    auto* table=ggml_new_tensor_2d(ctx,GGML_TYPE_Q5_K,width,rows);
    if (ggml_nbytes(table)!=std::size_t(rows)*1408 ||
        std::fread(table->data,1,ggml_nbytes(table),stdin)!=ggml_nbytes(table) ||
        std::fgetc(stdin)!=EOF || std::ferror(stdin)) {
        ggml_free(ctx);
        return 2;
    }
    auto* id=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
    ggml_set_i32_1d(id,0,token);

    // llama-graph.cpp's plain token path; qwen4exp.cpp's hc_init, one position.
    auto* embd=ggml_get_rows(ctx,table,id);
    auto* hidden=ggml_repeat_4d(ctx,ggml_reshape_3d(ctx,embd,width,1,1),width,streams,1,1);
    auto* graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,hidden);
    if (ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS ||
        hidden->type!=GGML_TYPE_F32 || !ggml_is_contiguous(hidden) ||
        ggml_nbytes(hidden)!=std::size_t(width*streams)*sizeof(float)) {
        ggml_free(ctx);
        return 3;
    }
    const auto sent=std::fwrite(hidden->data,1,ggml_nbytes(hidden),stdout);
    const bool ok=sent==ggml_nbytes(hidden) && std::fflush(stdout)==0;
    ggml_free(ctx);
    return ok?0:4;
}

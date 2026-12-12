#include <ggml-cpu.h>
#include <ggml-backend.h>
#include <ggml-nexus-profile.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

// Compare every output bit to the ordinary backend on this exact ISA.
// A second dispatch on the same threadpool must not leak any counters.
#define CHECK(v) do { if (!(v)) { std::fprintf(stderr, "failed: %s (%d)\n", #v, __LINE__);return 1; } } while (0)
int main() {
    ggml_cpu_init();
    const auto reg=ggml_backend_cpu_reg();
    const auto ctl=reinterpret_cast<nx_cpu_fp_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_fp_v1"));
    const auto trace=reinterpret_cast<nx_cpu_trace_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_trace_v1"));
    CHECK(ctl && trace);
    const auto lanes=ctl(nullptr,-1);
    if (lanes<0) {std::puts("portable CPU: FP16 fusion not compiled");return 0;}
    CHECK(lanes==2 || lanes==4);
    std::mt19937 gen(9135);
    std::uniform_real_distribution<float> rand(-2.0f,2.0f);
    int matched=0, fast=0, fallback=0;
    for (const int nth: {1,3,7}) {
        auto pp=ggml_threadpool_params_default(nth);
        std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&pp),ggml_threadpool_free);
        CHECK(pool && ctl(pool.get(),3)<0 && ctl(pool.get(),-2)<0);
        const int rows=131;
        for (int n: {64,256,320,576,896,1536,2056,4864,8192}) for (int cols:{1,2}) {
            std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({6u<<20,nullptr,false}),ggml_free);
            CHECK(ctx);
            auto w=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F16,n,rows);
            auto x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,n,cols);
            for (int r=0;r<rows;++r) for(int j=0;j<n;++j) {
                const float val=r==0 ? -0.0f : r==1 ? std::ldexp(float(j%7-3),-24) :
                                r==2 ? (j%2 ? -1.0f:1.0f) : rand(gen);
                static_cast<ggml_fp16_t *>(w->data)[r*n+j]=ggml_fp32_to_fp16(val);
            }
            for (int k=0;k<cols*n;++k) static_cast<float *>(x->data)[k]=rand(gen);
            auto out=ggml_mul_mat(ctx.get(),w,x);
            auto graph=ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph,out);
            auto plan=ggml_graph_plan(graph,nth,pool.get());
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data=work.data();
            CHECK(ctl(pool.get(),0)>=0 && ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
            std::vector<float> expected(rows*cols);
            std::memcpy(expected.data(),out->data,expected.size()*sizeof(float));
            for (int mode:{1,2}) {
                auto events=std::make_unique<nx_decode_trace_v1>();
                trace(pool.get(),events.get());
                const auto before=ctl(pool.get(),mode);
                std::memset(out->data,0xff,expected.size()*sizeof(float));
                CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
                trace(pool.get(),nullptr);
                CHECK(!std::memcmp(expected.data(),out->data,expected.size()*sizeof(float)));
                for (float v:expected) CHECK(std::isfinite(v));
                CHECK(events->graphs==1 && events->dropped==0 && events->threads>0 && events->threads<=uint64_t(nth));
                CHECK(events->calls[7]==(cols==1?1u:0u));
                CHECK(events->wall_us[7]<=events->graph_us);
                uint64_t observed=0;
                for (uint64_t t=0;t<events->threads;t++) observed+=events->lane[t].rows;
                const auto delta=ctl(pool.get(),-1)-before;
                if (cols==1 && n%64==0 && n>=256) {
                    CHECK(delta==1 && events->queue_calls[7]==1 && observed==rows); ++fast;
                } else {
                    CHECK(delta==0 && events->queue_calls[7]==0 && observed==0); ++fallback;
                }
                matched+=rows*cols;
            }
        }
    }
    std::printf("FP16 x F32, %lld rows/tile: %d float results bit-equal; %d fast and %d fallback graphs\n",
                (long long)lanes,matched,fast,fallback);
    CHECK(fast && fallback);
    return 0;
}

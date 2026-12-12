#include <ggml-cpu.h>
#include <ggml-backend.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

// Compare entire graph outputs, not just the argmax. Odd rows exercise
// tails; two columns and 4352-wide vectors must bypass the special path.
#define CHECK(v) do { if (!(v)) { std::fprintf(stderr, "failed: %s\n", #v); return 1; } } while (0)
int main() {
    ggml_cpu_init();
    const auto reg=ggml_backend_cpu_reg();
    using Fn=int64_t(*)(ggml_threadpool_t,int);
    const auto ctl=reinterpret_cast<Fn>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_cpu_stripes_v1"));
    CHECK(ctl);
    std::mt19937 gen(9135);
    std::uniform_real_distribution<float> rand(-2.0f,2.0f);
    int matched=0, fast=0, fallback=0;
    for (const int nth:{1,3,7}) {
        auto pp=ggml_threadpool_params_default(nth);
        std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&pp),ggml_threadpool_free);
        CHECK(pool);
        for (auto type:{GGML_TYPE_Q4_0,GGML_TYPE_Q5_0,GGML_TYPE_Q8_0,GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K}) {
            const auto trait=ggml_get_type_traits_cpu(type);
            const int rows=131;
            for (int n:{256,896,1536,4096,4352}) {
                if (n%ggml_blck_size(type)!=0) continue;
                for (int cols:{1,2}) {
                    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({4u<<20,nullptr,false}),ggml_free);
                    CHECK(ctx);
                    auto w=ggml_new_tensor_2d(ctx.get(),type,n,rows);
                    auto x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,n,cols);
                    std::vector<float> data(n);
                    for (int r=0;r<rows;++r) {
                        for (auto & f:data) f=r==0 ? 0 : rand(gen);
                        trait->from_float(data.data(),static_cast<uint8_t *>(w->data)+r*w->nb[1],n);
                    }
                    for (int k=0;k<cols*n;++k) static_cast<float *>(x->data)[k]=rand(gen);
                    auto out=ggml_mul_mat(ctx.get(),w,x);
                    auto graph=ggml_new_graph(ctx.get());
                    ggml_build_forward_expand(graph,out);
                    auto plan=ggml_graph_plan(graph,nth,pool.get());
                    std::vector<uint8_t> work(plan.work_size);
                    plan.work_data=work.data();
                    const auto prior=ctl(pool.get(),0);
                    CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
                    std::vector<float> expected(rows*cols);
                    std::memcpy(expected.data(),out->data,expected.size()*sizeof(float));
                    std::memset(out->data,0xff,expected.size()*sizeof(float));
                    CHECK(ctl(pool.get(),1)==prior);
                    CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
                    CHECK(!std::memcmp(expected.data(),out->data,expected.size()*sizeof(float)));
                    for (float v:expected) CHECK(std::isfinite(v));
                    const auto delta=ctl(pool.get(),-1)-prior;
                    if (cols>1 || n>4096 || trait->nrows!=1) { CHECK(delta==0); ++fallback; }
                    else { CHECK(delta==1); ++fast; }
                    matched+=rows*cols;
                }
            }
        }
    }
    std::printf("%d float results bit-equal; %d stripe graphs and %d fallback graphs\n",matched,fast,fallback);
    CHECK(fast && fallback);
    return 0;
}

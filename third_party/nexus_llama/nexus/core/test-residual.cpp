#include <ggml-cpu.h>
#include <ggml-backend.h>
#include <ggml-nexus-profile.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

// No user model: one-hot F32 inputs and synthetic Q5_1 blocks with a
// constant offset of one exercise threshold boundaries independently.
#define CHECK(v) do { if (!(v)) { std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#v);return 1; } } while (0)
int main() {
    ggml_cpu_init();
    const auto reg=ggml_backend_cpu_reg();
    const auto weights=reinterpret_cast<nx_cpu_weight_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_weight_only_v1"));
    const auto set=reinterpret_cast<nx_cpu_residual_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_residual_v1"));
    const auto dense=reinterpret_cast<nx_cpu_dense_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_dense_v1"));
    CHECK(weights && set && dense);
    constexpr int n=256,rows=67;
    const float gates[]={-.32f,-.2f,-.072f,-.07f,0.f,.06f,.068f,.1f,.24f,1.f,-3.5f,-4.f,-5.5f,-6.f};
    constexpr int count=sizeof(gates)/sizeof(float);
    const int role[]={1,2,2,0,0,0,2,2,1,1,1,2,2,0};
    for (const int nth:{1,4}) {
        auto pp=ggml_threadpool_params_default(nth);
        std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&pp),ggml_threadpool_free);
        nx_residual_stats_v1 tmp{};
        CHECK(pool && set(pool.get(),2,&tmp)<0);
        nx_weight_stats_v1 use{};
        CHECK(weights(pool.get(),2,&use)==2);
        CHECK(set(pool.get(),3,&tmp)<0 && set(pool.get(),1,nullptr)<0);
        for (const int cols:{1,4,7}) for (const bool extra:{false,true}) {
            std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({4u<<20,nullptr,false}),ggml_free);
            CHECK(ctx);
            auto gw=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,n,rows);
            auto uw=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_Q5_1,n,rows);
            auto x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,n,cols);
            std::memset(gw->data,0,ggml_nbytes(gw));
            std::memset(uw->data,0,ggml_nbytes(uw));
            std::memset(x->data,0,ggml_nbytes(x));
            for (int c=0;c<cols;++c) {
                static_cast<float *>(x->data)[n*c+c]=1.0f;
                for (int r=0;r<rows;++r) static_cast<float *>(gw->data)[n*r+c]=gates[(r+c)%count];
            }
            const uint16_t one=0x3c00;
            for (size_t j=0;j<ggml_nbytes(uw);j+=ggml_type_size(GGML_TYPE_Q5_1))
                std::memcpy(static_cast<uint8_t *>(uw->data)+j+2,&one,sizeof(one));
            auto gate=ggml_mul_mat(ctx.get(),gw,x);
            auto up=ggml_mul_mat(ctx.get(),uw,x);
            auto act=ggml_swiglu_split(ctx.get(),gate,up);
            auto out=extra?ggml_add(ctx.get(),act,up):act;
            auto graph=ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph,out);
            auto plan=ggml_graph_plan(graph,nth,pool.get());
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data=work.data();
            for (int mode:{0,1,2,0}) {
                nx_residual_stats_v1 stats{};
                CHECK(set(pool.get(),mode,&stats)==mode);
                CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
                uint64_t expected=0,zeros=0,rescued=0,observed=0,skipped=0,restored=0;
                for (int c=0;c<cols;++c) for (int r=0;r<rows;++r) {
                    const int index=(r+c)%count;
                    bool skip=false;
                    if (mode && !extra) {
                        ++expected;
                        skip=role[index]==0 || (mode==1 && role[index]==2);
                        if (skip) ++zeros;
                        if (mode==2 && role[index]==2) ++rescued;
                    }
                    CHECK(static_cast<float *>(up->data)[c*rows+r]==(skip?0.f:1.f));
                }
                for (auto & lane:stats.lane) {
                    observed+=lane.eligible; skipped+=lane.skipped; restored+=lane.restored;
                    CHECK(lane.eligible_elements==lane.eligible*n && lane.skipped_elements==lane.skipped*n);
                    CHECK(lane.restored_elements==lane.restored*n);
                }
                CHECK(expected==observed && zeros==skipped && rescued==restored);
            }
            auto reject=[](void *,const ggml_tensor *)->const uint8_t *{return nullptr;};
            CHECK(dense(pool.get(),reject,nullptr)<0 && dense(pool.get(),reject,&tmp)==0);
            CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_FAILED);
            CHECK(dense(pool.get(),nullptr,nullptr)==0);
            CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
        }
        // Routed split-SwiGLU: two experts per token in alternating order;
        // the up tensor has [row, route, token] rather than [row, token].
        {
            constexpr int k=2, tokens=3;
            std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({4u<<20,nullptr,false}),ggml_free);
            CHECK(ctx);
            auto gw=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,n,rows,k);
            auto uw=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_Q5_1,n,rows,k);
            auto x=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,n,1,tokens);
            auto ids=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,k,tokens);
            std::memset(gw->data,0,ggml_nbytes(gw));
            std::memset(uw->data,0,ggml_nbytes(uw));
            std::memset(x->data,0,ggml_nbytes(x));
            for (int c=0;c<tokens;++c) {
                static_cast<float *>(x->data)[n*c+c]=1.0f;
                for (int a=0;a<k;++a) {
                    static_cast<int32_t *>(ids->data)[c*k+a]=(c+a)%k;
                    for (int r=0;r<rows;++r)
                        static_cast<float *>(gw->data)[n*(a*rows+r)+c]=gates[(r+c+3*a)%count];
                }
            }
            const uint16_t one=0x3c00;
            for (size_t j=0;j<ggml_nbytes(uw);j+=ggml_type_size(GGML_TYPE_Q5_1))
                std::memcpy(static_cast<uint8_t *>(uw->data)+j+2,&one,sizeof(one));
            auto gate=ggml_mul_mat_id(ctx.get(),gw,x,ids);
            auto up=ggml_mul_mat_id(ctx.get(),uw,x,ids);
            auto act=ggml_swiglu_split(ctx.get(),gate,up);
            auto graph=ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph,act);
            auto plan=ggml_graph_plan(graph,nth,pool.get());
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data=work.data();
            CHECK(set(pool.get(),2,&tmp)==2);
            CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
            for (int c=0;c<tokens;++c) for (int a=0;a<k;++a) for (int r=0;r<rows;++r) {
                const int expert=(c+a)%k;
                const int index=(r+c+3*expert)%count;
                CHECK(static_cast<float *>(up->data)[(c*k+a)*rows+r]==(role[index]?1.f:0.f));
            }
            uint64_t checked=0;
            for (auto & lane:tmp.lane) checked+=lane.eligible;
            CHECK(checked==k*tokens*rows);
            CHECK(set(pool.get(),0,nullptr)==0);
        }
    }
}

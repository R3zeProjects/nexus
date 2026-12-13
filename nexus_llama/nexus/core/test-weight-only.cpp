#include <ggml-cpu.h>
#include <ggml-backend.h>
#include <ggml-nexus-profile.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

// Construct deterministic byte patterns, not a second quantization of any
// input model. Keep scale fields finite. For every output independently
// expand with ggml's public decoder and apply its F32 dot on this exact ISA.
#define CHECK(v) do { if (!(v)) { std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#v);return 1; } } while (0)
static void fill(ggml_tensor * w, std::mt19937 & gen) {
    const auto t=w->type;
    const size_t size=ggml_type_size(t);
    auto * data=static_cast<uint8_t *>(w->data);
    for (size_t i=0;i<ggml_nbytes(w);i+=size) {
        uint8_t * p=data+i;
        for (size_t j=0;j<size;j++) p[j]=uint8_t(gen());
        // Generated finite IEEE halves include opposite signs and subnormals.
        const uint16_t scale=uint16_t((gen()&32768u) | (1u+gen()%15123u));
        const uint16_t bias=uint16_t((gen()&32768u) | (1u+gen()%14253u));
        size_t delta=t==GGML_TYPE_Q6_K ? size-2 : 0;
        std::memcpy(p+delta,&scale,2);
        if(t==GGML_TYPE_Q4_1 || t==GGML_TYPE_Q5_1 || t==GGML_TYPE_Q4_K || t==GGML_TYPE_Q5_K)
            std::memcpy(p+2,&bias,2);
    }
}
int main() {
    ggml_cpu_init();
    const auto reg=ggml_backend_cpu_reg();
    const auto fn=reinterpret_cast<nx_cpu_weight_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_weight_only_v1"));
    const auto set_bands=reinterpret_cast<nx_cpu_band_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_bands_v1"));
    CHECK(fn && set_bands);
    const int capability=fn(nullptr,0,nullptr);
    std::mt19937 gen(9135);
    std::uniform_real_distribution<float> rand(-2,2);
    int matched=0, fast_graphs=0, dense=0, routed=0, refused=0;
    uint64_t launched[2][2]={}, fused_rows[2][2]={}, reference_rows[2][2]={};
    for (const int nth:{1,4}) {
        auto pp=ggml_threadpool_params_default(nth);
        std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&pp),ggml_threadpool_free);
        CHECK(pool && fn(pool.get(),2,nullptr)<0);
        for (auto type:{GGML_TYPE_Q4_0,GGML_TYPE_Q4_1,GGML_TYPE_Q5_0,GGML_TYPE_Q5_1,
                GGML_TYPE_Q8_0,GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_BF16}) {
            const auto trait=ggml_get_type_traits(type);
            const auto cpu=ggml_get_type_traits_cpu(GGML_TYPE_F32);
            CHECK(trait->to_float && cpu->vec_dot);
            for (int n:{128,256,288,512,576,896,2048,8192}) {
                if (n%ggml_blck_size(type)!=0) continue;
                for (int which:{0,1,2,3,4,5}) {
                    const bool moe=which==2 || which==3;
                    // Uneven row counts and multiple contiguous decode jobs.
                    const int rows=which==0 && n<=896 ? 1103 : 19;
                    const int experts=moe ? (n==2048 && type==GGML_TYPE_Q5_K ? 256 : 5):1;
                    const int k=moe ? (experts==256 ? 8:3):1;
                    const int tokens=which==0 ? 1:which==4 ? 7:which==5 ? 32:3;
                    const int input_groups=which==3 ? k:1;
                    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({10u<<20,nullptr,false}),ggml_free);
                    CHECK(ctx);
                    auto w=ggml_new_tensor_3d(ctx.get(),type,n,rows,experts);
                    auto x=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,n,moe?input_groups:tokens,moe?tokens:1);
                    fill(w,gen);
                    auto * a=static_cast<float *>(x->data);
                    for (int i=0;i<n*input_groups*tokens;++i) a[i]=rand(gen);
                    ggml_tensor * ids=nullptr;
                    int32_t * picks=nullptr;
                    if (moe) {
                        ids=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,k,tokens);
                        picks=static_cast<int32_t *>(ids->data);
                        for (int j=0;j<tokens*k;++j) picks[j]=(j*7+1)%experts;
                        picks[0]=experts-1; picks[k]=-1; picks[k+1]=picks[0];
                    }
                    ggml_tensor * multiplier=nullptr;
                    if (moe && which==3) {
                        multiplier=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,experts);
                        for (int j=0;j<experts;++j) static_cast<float *>(multiplier->data)[j]=float(j%3+1)*0.25f;
                    }
                    auto out=moe ? ggml_mul_mat_id_ext(ctx.get(),w,x,ids,multiplier,nullptr):ggml_mul_mat(ctx.get(),w,x);
                    auto graph=ggml_new_graph(ctx.get());
                    ggml_build_forward_expand(graph,out);
                    auto plan=ggml_graph_plan(graph,nth,pool.get());
                    std::vector<uint8_t> work(plan.work_size);
                    plan.work_data=work.data();
                    std::vector<float> expected(rows*k*tokens,0.0f), buffer(n);
                    for (int j=0;j<k*tokens;++j) {
                        int id=moe?picks[j]:0;
                        if(id<0) continue;
                        const float * v=a+n*((j/k)*input_groups+(j%k)%input_groups);
                        for (int r=0;r<rows;++r) {
                            trait->to_float(static_cast<uint8_t *>(w->data)+id*w->nb[2]+r*w->nb[1],buffer.data(),n);
                            cpu->vec_dot(n,expected.data()+j*rows+r,0,buffer.data(),0,v,0,1);
                            if (multiplier) expected[j*rows+r]*=static_cast<float *>(multiplier->data)[id];
                        }
                    }
                    for (const int mode:{1,2}) {
                        nx_weight_stats_v1 info{};
                        CHECK(fn(pool.get(),mode,&info)==mode);
                        nx_band_stats_v1 bands{};
                        CHECK(set_bands(pool.get(),&bands)==(mode==2?0:-1));
                        std::memset(out->data,0xff,expected.size()*sizeof(float));
                        CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
                        if (std::memcmp(expected.data(),out->data,expected.size()*sizeof(float))) {
                            std::fprintf(stderr,"mismatch %s, k=%d, mode=%d, case=%d\n",ggml_type_name(type),n,mode,which);
                            return 1;
                        }
                        if (mode==2 && tokens==1 && n<=896 && (type==GGML_TYPE_Q5_1 || type==GGML_TYPE_Q8_0 ||
                            type==GGML_TYPE_Q5_K || type==GGML_TYPE_Q6_K)) {
                            CHECK(bands.products==1 && bands.rows==uint64_t(rows) && bands.jobs<bands.legacy_jobs);
                        } else if (moe || tokens>1) CHECK(bands.products==0);
                        CHECK(info.calls==1 && info.routed==uint64_t(moe) && info.graphs==1);
                        uint64_t fast=0, slow=0, expanded=0, shared_cols=0;
                        CHECK(info.expected_dense==uint64_t(!moe) && info.expected_routed==uint64_t(moe));
                        CHECK(info.completed_discrepancies==0);
                        for(auto & l:info.lane) {
                            fast+=l.fast;slow+=l.slow;expanded+=l.expanded;shared_cols+=l.shared_cols;
                            CHECK(l.fast_routed==(moe?l.fast:0) && l.slow_routed==(moe?l.slow:0));
                        }
                        ++launched[mode-1][moe];
                        fused_rows[mode-1][moe]+=fast;
                        reference_rows[mode-1][moe]+=slow;
                        CHECK(fast+slow==uint64_t(rows*(moe ? k*tokens-1:1)));
                        if(mode==1 || type==GGML_TYPE_BF16) CHECK(fast==0);
                        if(capability==2 && mode==2 && type!=GGML_TYPE_BF16 && n%64==0)
                            CHECK(fast>0);
                        if(moe || tokens==1 || !fast) CHECK(!expanded && !shared_cols);
                        else {
                            CHECK(expanded==fast && expanded==uint64_t(rows));
                            if(tokens==32) CHECK(shared_cols==uint64_t(rows*32));
                            if(tokens==7) CHECK(shared_cols==uint64_t(rows*4) || shared_cols==uint64_t(rows*6) || shared_cols==uint64_t((rows-1)*6+4));
                        }
                        if(fast) ++fast_graphs;
                        if(moe) ++routed; else ++dense;
                        matched+=int(expected.size());
                        if(moe && type==GGML_TYPE_Q5_K && n==2048 && mode==2) {
                            picks[0]=experts;
                            CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_FAILED);
                            picks[0]=experts-1;
                            CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
                            CHECK(!std::memcmp(expected.data(),out->data,expected.size()*sizeof(float)));
                            ++refused;
                        }
                        CHECK(fn(pool.get(),0,nullptr)==0);
                    }
                }
            }
        }
        // Unsupported storage and widths must fail without entering the legacy path.
        for(int variant:{0,1,2}) {
            std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({6u<<20,nullptr,false}),ggml_free);
            const int n=variant==1 ? 16640 : 512;
            auto w=ggml_new_tensor_2d(ctx.get(),variant==0?GGML_TYPE_Q3_K:GGML_TYPE_Q5_K,n,19);
            auto x=ggml_new_tensor_2d(ctx.get(),variant==2?GGML_TYPE_BF16:GGML_TYPE_F32,n,1);
            auto out=ggml_mul_mat(ctx.get(),w,x);
            auto graph=ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph,out);
            auto plan=ggml_graph_plan(graph,nth,pool.get());
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data=work.data();
            nx_weight_stats_v1 info{};
            CHECK(fn(pool.get(),2,&info)==2);
            CHECK(ggml_graph_compute(graph,&plan)==GGML_STATUS_FAILED && !info.calls && !info.graphs);
            CHECK(fn(pool.get(),0,nullptr)==0);
            ++refused;
        }
    }
    for(int m:{0,1}) for(int id:{0,1})
        std::printf("%s %s: scheduled=entered=%llu, fused_rows=%llu, F32_reference_rows=%llu, discrepancies=0\n",
            m?"fused":"reference", id?"routed":"dense", (unsigned long long)launched[m][id],
            (unsigned long long)fused_rows[m][id],(unsigned long long)reference_rows[m][id]);
    std::printf("weight-only: %d FP32 results bit-equal; %d dense, %d routed, %d SIMD graphs; %d invalid paths refused\n",
        matched,dense,routed,fast_graphs,refused);
    return 0;
}

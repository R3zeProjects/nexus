// Rectangle boundaries, finite extreme and subnormal half scales, and
// close rivals. Always compare bytes with the same ISA's GGML reference.
#include <ggml-cpu.h>
#include <ggml-backend.h>
#include <ggml-nexus-profile.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>
#define REQUIRE(c) do { if(!(c)) {std::fprintf(stderr,"failed at line %d: %s\n",__LINE__,#c);return 1;} } while(0)

int main() {
    ggml_cpu_init();
    const auto reg=ggml_backend_cpu_reg();
    const auto select=reinterpret_cast<nx_cpu_weight_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_weight_only_v1"));
    const auto cost=reinterpret_cast<nx_cpu_factor_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_factor_v1"));
    REQUIRE(select && cost);
    if(select(nullptr,0,nullptr)!=2) {std::puts("no SIMD factor path on this build");return 0;}
    std::mt19937 gen(115319);
    uint64_t checked=0, identical_rows=0, saved=0, graphs=0;
    for(int nt:{1,4}) {
        auto pp=ggml_threadpool_params_default(nt);
        std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&pp),ggml_threadpool_free);
        REQUIRE(pool);
        for(auto type:{GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_Q4_K}) for(int width:{256,512,8192,8448,16384})
        for(int cols:{1,2,3,4,5,7,8,11,31,32,33,64,65}) {
            const int rows=19;
            std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({16u<<20,nullptr,false}),ggml_free);
            REQUIRE(ctx);
            auto * w=ggml_new_tensor_2d(ctx.get(),type,width,rows);
            auto * x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,width,cols);
            const size_t size=ggml_type_size(type);
            const uint16_t half[]={0,0x8000,1,0x8001,0x03ff,0x0400,0x3c00,0xbc00,0x7bff,0xfbff};
            auto * data=static_cast<uint8_t *>(w->data);
            for(size_t i=0;i<ggml_nbytes(w)/size;++i) {
                uint8_t * p=data+i*size;
                for(size_t j=0;j<size;++j)
                    p[j]=i%11==3?0xff:i%11==5?0:i%11==8?0x80:uint8_t(gen());
                if (type==GGML_TYPE_Q6_K) std::memcpy(p+208,half+i%10,2);
                else { std::memcpy(p,half+i%10,2); std::memcpy(p+2,half+((i+3)%10),2); }
            }
            // Identical rows straddle a 16-row work boundary, including the
            // odd fallback at the end of the last tile.
            std::memcpy(data+16*w->nb[1],data+15*w->nb[1],w->nb[1]);
            std::memcpy(data+18*w->nb[1],data+15*w->nb[1],w->nb[1]);
            auto * a=static_cast<float *>(x->data);
            for(int i=0;i<width*cols;++i) {
                float v;
                if(i%11==0) v=(i&1)?-0.0f:0.0f;
                else if(i%11==1) v=std::nextafter(1.0f,2.0f);
                else if(i%11==2) v=std::nextafter(1.0f,0.0f);
                else v=std::ldexp(float(int(gen()%8193)-4096),int(gen()%25)-24);
                a[i]=v;
            }
            auto * y=ggml_mul_mat(ctx.get(),w,x);
            auto * graph=ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph,y);
            auto plan=ggml_graph_plan(graph,nt,pool.get());
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data=work.data();
            std::vector<float> expected(size_t(cols)*rows);
            nx_weight_stats_v1 reference{}, actual{};
            nx_factor_stats_v1 stats{};
            REQUIRE(select(pool.get(),1,&reference)==1);
            REQUIRE(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
            std::memcpy(expected.data(),y->data,expected.size()*4);
            std::memset(y->data,0xff,expected.size()*4);
            REQUIRE(select(pool.get(),2,&actual)==2);
            cost(pool.get(),&stats);
            REQUIRE(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
            REQUIRE(!std::memcmp(expected.data(),y->data,expected.size()*4));
            for(int c=0;c<cols;++c) {
                const auto * r=expected.data()+c*rows;
                REQUIRE(std::isfinite(r[15]) && r[15]==r[16] && r[15]==r[18]);
                ++identical_rows;
            }
            REQUIRE(stats.q5_blocks+stats.q6_blocks+stats.q4_blocks==uint64_t(rows)*(width/256));
            REQUIRE(stats.prefill_rows==uint64_t(cols==1?0:rows));
            REQUIRE(stats.prior_input==(cols==1?0:uint64_t(rows)*width*cols));
            REQUIRE(stats.current_input+stats.current_weights<=stats.prior_input+stats.prior_weights);
            REQUIRE(stats.shared_dot_count==stats.rectangle_rows*uint64_t((cols/3)*3));
            REQUIRE(!actual.completed_discrepancies && actual.calls==1 && actual.expected_dense==1);
            saved+=4*(stats.prior_input+stats.prior_weights-stats.current_input-stats.current_weights);
            checked+=expected.size();++graphs;
            REQUIRE(select(pool.get(),0,nullptr)==0);
        }
    }
    REQUIRE(saved>0);
    std::printf("factor: %llu graphs, %llu F32 outputs bit-equal; %llu boundary ties; %llu logical bytes saved\n",
      (unsigned long long)graphs,(unsigned long long)checked,(unsigned long long)identical_rows,(unsigned long long)saved);
    return 0;
}

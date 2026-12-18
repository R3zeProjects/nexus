// Read bounded original matrix slices. Time only strict GGML products, not a
// language model. The rejected scalar identity test is deliberately separate.
#include <ggml-cpu.h>
#include <ggml-backend.h>
#include <ggml-nexus-profile.h>
#include <gguf.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using JSON=nlohmann::json;
static void check(bool ok,const char * why) { if (!ok) throw std::runtime_error(why); }
static uint32_t bits(float f) { uint32_t out; std::memcpy(&out,&f,4);return out; }
static float f16(const uint8_t * p) { uint16_t u;std::memcpy(&u,p,2);return ggml_fp16_to_fp32(u); }

// In real arithmetic the factors can move outside the dot. Does that
// preserve the original F32 expansion and FMA order even within ONE group?
// Independent negative control, not a selectable worker implementation.
static JSON regroup(const uint8_t * data, int n, int rows, bool six, const float * a) {
    const int bytes=six?210:176;
    const auto decode=ggml_get_type_traits(six?GGML_TYPE_Q6_K:GGML_TYPE_Q5_K)->to_float;
    uint64_t groups=0, mismatch=0, reversal=0, expansion_error=0;
    double max_error=0;
    JSON example=nullptr;
    for (int row=0; row<rows; ++row) for (int col=0;col<n;col+=256) {
        const auto * p=data+bytes*((row*n+col)/256);
        float deq[256]; decode(p,deq,256);
        const int length=six?16:32;
        for (int first=0; first<256; first+=length) {
            const int g=first/length;
            float alpha,beta=0;
            if (six) {
                alpha=f16(p+208)*int8_t(p[192+g]);
            } else {
                const uint8_t * meta=p+4;
                const int scale=g<4?(meta[g]&63):((meta[g+4]&15)|((meta[g-4]>>6)<<4));
                const int minimum=g<4?(meta[g+4]&63):((meta[g+4]>>4)|((meta[g]>>6)<<4));
                alpha=f16(p)*scale; beta=-f16(p+2)*minimum;
            }
            float actual=0, qdot=0, xsum=0;
            for (int k=first;k<first+length;++k) {
                const int j=k%32;
                int q;
                if (six) {
                    const int part=k/128, lane=(k%128)/32;
                    const int low=(p[64*part+32*(lane&1)+j]>>((lane&2)*2))&15;
                    const int high=(p[128+32*part+j]>>(lane*2))&3;
                    q=(low|(high<<4))-32;
                } else {
                    q=((p[48+32*(g/2)+j]>>((g&1)*4))&15)|(((p[16+j]>>g)&1)<<4);
                }
                const float f=std::fma(alpha,float(q),beta);
                if (f!=deq[k]) ++expansion_error;
                const float x=a[col+k];
                actual=std::fma(deq[k],x,actual);
                qdot=std::fma(float(q),x,qdot); xsum+=x;
            }
            const float candidate=std::fma(alpha,qdot,beta*xsum);
            ++groups;
            if (bits(actual)!=bits(candidate)) ++mismatch;
            max_error=std::max(max_error,std::fabs(double(actual)-candidate));
            const float rival=std::nextafter(actual,candidate);
            if ((candidate>rival && rival>actual) || (candidate<rival && rival<actual)) {
                ++reversal;
                if(example.is_null()) example={{"row",row},{"first",col+first},{"strict",actual},{"competitor",rival},{"outside",candidate}};
            }
        }
    }
    check(!expansion_error,"integer expansion mismatch");
    return {{"scope","isolated scalar group FMA; constructed near-tie rival, not network logits"},
            {"groups",groups},{"outside_dot_mismatch",mismatch},{"exact_expansion_numeric_error",expansion_error},
            {"near_tie_possible_flips",reversal},{"first_flip",example},{"max_abs_error",max_error}};
}

int main(int argc,char ** argv) try {
    check(argc==2 || argc==3,"usage: nexus-factor-check model.gguf [repetitions]");
    int reps=argc==3?std::stoi(argv[2]):64;
    check(reps>0 && reps<=512,"invalid repetitions");
    ggml_cpu_init();
    const auto fn=reinterpret_cast<nx_cpu_weight_fn_v1>(ggml_backend_reg_get_proc_address(
        ggml_backend_cpu_reg(),"ggml_nexus_weight_only_v1"));
    check(fn && fn(nullptr,0,nullptr)==2,"SIMD strict path required");
    auto pp=ggml_threadpool_params_default(1);
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&pp),ggml_threadpool_free);
    check(bool(pool),"no pool");
    ggml_context * raw=nullptr;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> gguf(gguf_init_from_file(argv[1],{true,&raw}),gguf_free);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(raw,ggml_free);
    check(gguf && ctx,"invalid GGUF");
    std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
    const auto size=std::streamoff(file.tellg());
    JSON report={{"scope","One CPU thread; original GGUF slices with synthetic native F32 columns; not token throughput"},
                 {"threads",1},{"dag_api",ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(),"ggml_nexus_dag_v1")!=nullptr},
                 {"factor_api",ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(),"ggml_nexus_factor_v1")!=nullptr},
                 {"experiments",JSON::array()}};
    std::mt19937 gen(32075);
    for(auto type:{GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_Q5_1,GGML_TYPE_Q8_0}) {
        int64_t chosen=-1; ggml_tensor * src=nullptr;
        for (int64_t j=0;j<gguf_get_n_tensors(gguf.get());++j) {
            if(gguf_get_tensor_type(gguf.get(),j)!=type) continue;
            auto * t=ggml_get_tensor(ctx.get(),gguf_get_tensor_name(gguf.get(),j));
            if (t && t->ne[0]>=256 && t->ne[0]<=8192 && t->ne[0]%64==0 && t->ne[1]>=256) {
                chosen=j;src=t;break;
            }
        }
        if(chosen<0) continue;
        const int n=int(src->ne[0]), rows=256;
        const uint64_t base=gguf_get_data_offset(gguf.get()), offset=gguf_get_tensor_offset(gguf.get(),chosen);
        const size_t bytes=rows*ggml_row_size(type,n);
        check(size>=0 && base<=uint64_t(size) && offset<=uint64_t(size)-base && bytes<=uint64_t(size)-base-offset &&
              bytes<=gguf_get_tensor_size(gguf.get(),chosen),"missing payload");
        for (int cols:{1,23,32}) {
            std::unique_ptr<ggml_context,decltype(&ggml_free)> graph_ctx(ggml_init({16u<<20,nullptr,false}),ggml_free);
            check(bool(graph_ctx),"no context");
            auto * w=ggml_new_tensor_2d(graph_ctx.get(),type,n,rows);
            auto * x=ggml_new_tensor_2d(graph_ctx.get(),GGML_TYPE_F32,n,cols);
            file.seekg(std::streamoff(base+offset));
            check(bool(file.read(static_cast<char *>(w->data),std::streamsize(bytes))),"short read");
            auto * a=static_cast<float *>(x->data);
            for (int i=0;i<n*cols;++i) {
                const auto u=uint32_t((gen()&0x807fffffU)|0x3f000000U);
                std::memcpy(a+i,&u,4);
            }
            auto * z=ggml_mul_mat(graph_ctx.get(),w,x);
            auto * graph=ggml_new_graph(graph_ctx.get());
            ggml_build_forward_expand(graph,z);
            auto plan=ggml_graph_plan(graph,1,pool.get());
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data=work.data();
            nx_weight_stats_v1 ref{}, fast{};
            check(fn(pool.get(),1,&ref)==1 && ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"reference dot failed");
            std::vector<float> expected(size_t(rows)*cols);
            std::memcpy(expected.data(),z->data,expected.size()*4);
            check(fn(pool.get(),2,&fast)==2,"no fast mode");
            for(int i=0;i<2;++i) check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"warmup failed");
            const int loops=cols==1?reps:std::max(1,reps/12);
            const auto start=std::chrono::steady_clock::now();
            for (int i=0;i<loops;++i) check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"product failed");
            const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            check(!std::memcmp(expected.data(),z->data,expected.size()*4),"optimized result changed");
            check(fast.lane[0].fast==uint64_t(rows)*(2+loops) && !fast.lane[0].slow && !fast.completed_discrepancies,"wrong arithmetic");
            check(fn(pool.get(),0,nullptr)==0,"cleanup failed");
            uint64_t digest=14695981039346656037ULL;
            for (float v:expected) {digest^=bits(v);digest*=1099511628211ULL;}
            JSON r={{"name",gguf_get_tensor_name(gguf.get(),chosen)},{"type",ggml_type_name(type)},{"weight_bytes",bytes},
                {"rows",rows},{"width",n},{"columns",cols},{"samples",loops},{"wall_us",us},{"mean_us",us/loops},
                {"f32_dot_equal",true},{"output_digest",digest}};
            if(cols==1 && (type==GGML_TYPE_Q5_K || type==GGML_TYPE_Q6_K))
                r["rejected"]=regroup(static_cast<uint8_t *>(w->data),n,rows,type==GGML_TYPE_Q6_K,a);
            report["experiments"].push_back(r);
        }
    }
    check(!report["experiments"].empty(),"missing matrix fixtures");
    std::cout<<report.dump(2)<<'\n';
    return 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n'; return 1;
}

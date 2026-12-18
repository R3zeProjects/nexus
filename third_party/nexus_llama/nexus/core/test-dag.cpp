// Independent shortest-path oracle, padded route maps, bounded workspace,
// preservation of every selected output and the original F32 tree.
#include <ggml-cpu.h>
#include <ggml-backend.h>
#include <ggml-nexus-profile.h>
#include "nexus-dag.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#define CHECK(x) do { if(!(x)) {std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#x);return 1;} } while(0)

static std::pair<int,int> enumerate(int left,int rows) {
    if (!left) return {0,0};
    std::pair<int,int> best={100000,100000};
    for(int width=1;width<=std::min(left,3);++width) {
        auto path=enumerate(left-width,rows);
        path.first+=width==1?2*rows:width+rows;
        path.second+=width==1;
        best=std::min(best,path);
    }
    return best;
}
static void populate(ggml_tensor * w, std::mt19937 & gen) {
    const auto type=w->type;
    const auto bytes=ggml_type_size(type);
    const uint16_t half[]={0,0x8000,1,0x8001,0x03ff,0x0400,0x3c00,0xbc00,0x7bff,0xfbff};
    auto p=static_cast<uint8_t *>(w->data);
    for(size_t i=0;i<ggml_nbytes(w)/bytes;++i,p+=bytes) {
        for(size_t j=0;j<bytes;++j) p[j]=uint8_t(gen());
        std::memcpy(p+(type==GGML_TYPE_Q6_K?208:0),half+i%10,2);
        if(type==GGML_TYPE_Q5_K || type==GGML_TYPE_Q5_1) std::memcpy(p+2,half+((i+3)%10),2);
    }
}
int main() {
    nx_dag_path paths[NX_DAG_COLUMNS+1]{};
    for(int rows: {1,2}) {
        nx_dag_paths(paths,NX_DAG_COLUMNS,rows);
        for(int n=1;n<=NX_DAG_COLUMNS;++n) {
            unsigned remain=n,loads=0,ones=0;
            while(remain) {
                unsigned k=paths[remain].width;
                CHECK(k>0 && k<=3 && k<=remain);
                loads+=k==1?2*rows:k+rows; ones+=k==1; remain-=k;
            }
            CHECK(loads==paths[n].operands && ones==paths[n].singletons);
            if(n<=16) {
                auto p=enumerate(n,rows);
                CHECK(p.first==int(loads) && p.second==int(ones));
            }
            if(n>1) CHECK(ones==0 && loads==unsigned(n+rows*((n+2)/3)));
        }
        CHECK(paths[4].width==2 && paths[7].width==3);
    }
    // Stable sort with strides larger than the encoded integer. Check all
    // 1024 ordinals, zero-mask bucket, long runs and capacity refusal.
    struct Pick {int32_t id; int32_t guard;};
    struct Token {Pick rank[8]; uint64_t guard;};
    Token tok[128]{};
    for (int j=0;j<128;++j) for(int k=0;k<8;++k)
        tok[j].rank[k].id=(j+k)%17==0?-1:(j<72?4:(j*7+k)%256);
    auto * raw=reinterpret_cast<uint8_t *>(tok);
    nx_dag_plan plan{};
    CHECK(nx_dag_build(&plan,raw,8,128,sizeof(Pick),sizeof(Token),256,2));
    int seen[1024]={};
    for(int i=0;i<plan.jobs;++i) {
        CHECK(plan.begin[i+1]>plan.begin[i] && plan.begin[i+1]-plan.begin[i]<=64);
        for(int j=plan.begin[i];j<plan.begin[i+1];++j) {
            const auto idx=plan.order[j];
            CHECK(idx<1024 && ++seen[idx]==1);
            const int id=tok[idx/8].rank[idx%8].id;
            CHECK(plan.group[i]==(id<0?256:id));
            if(j>plan.begin[i]) CHECK(idx>plan.order[j-1]);
        }
    }
    CHECK(plan.valid+plan.masked==1024 && plan.begin[plan.jobs]==1024 && plan.masked && plan.shared);
    CHECK(!nx_dag_build(&plan,raw,8,129,sizeof(Pick),sizeof(Token),256,1));
    CHECK(!nx_dag_build(&plan,raw,8,128,sizeof(Pick),sizeof(Token),513,1));
    tok[0].rank[0].id=256;
    CHECK(!nx_dag_build(&plan,raw,8,128,sizeof(Pick),sizeof(Token),256,1) && plan.jobs==0);
    tok[0].rank[0].id=-2;
    CHECK(!nx_dag_build(&plan,raw,8,128,sizeof(Pick),sizeof(Token),256,1) && plan.jobs==0);
    int32_t unique[]={0,1,2,3};
    CHECK(!nx_dag_build(&plan,reinterpret_cast<uint8_t *>(unique),1,4,4,4,4,1) && plan.jobs==0);
    std::puts("DAG: 32 exhaustive and 128 bounded paths, padded map 1024/1024, mask and limits passed");
    ggml_cpu_init();
    const auto reg=ggml_backend_cpu_reg();
    const auto mode=reinterpret_cast<nx_cpu_weight_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_weight_only_v1"));
    const auto attach=reinterpret_cast<nx_cpu_dag_fn_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_dag_v1"));
    CHECK(mode && attach);
    if(mode(nullptr,0,nullptr)!=2) {std::puts("SIMD path unavailable on this build");return 0;}
    std::mt19937 gen(33935);
    int exact=0,grouped=0,planned=0,recovered=0,skipped=0,paired=0,graphs=0;
    for(int nt:{1,4}) {
        auto pp=ggml_threadpool_params_default(nt);
        std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&pp),ggml_threadpool_free);
        CHECK(pool);
        for(auto type:{GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_Q5_1,GGML_TYPE_Q8_0})
        for(int variant:{0,1,2,3,4,5,6}) {
            const bool route=variant!=0;
            const int n=variant==4?8448:variant==5?256:1024;
            const int rows=19,experts=variant==3?256:variant==5?3:8;
            const int positions=variant==6?65:variant==5?2:variant==1?1:13;
            const int picks=variant==5?1:8;
            const int in=variant==2||variant==5?1:picks;
            std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({32u<<20,nullptr,false}),ggml_free);
            CHECK(ctx);
            auto w=ggml_new_tensor_3d(ctx.get(),type,n,rows,route?experts:1);
            auto x=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,n,route?in:1,route?positions:1);
            auto * a=static_cast<float *>(x->data);
            populate(w,gen);
            for(int i=0;i<ggml_nelements(x);++i) a[i]=float(int(gen()%8193)-4096)*0.0009765625f;
            ggml_tensor * ids=nullptr,* scale=nullptr;
            int32_t * idx=nullptr;
            if(route) {
                ids=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,picks,positions);
                idx=static_cast<int32_t *>(ids->data);
                for(int j=0;j<positions*picks;++j) idx[j]=(j*7+3)%std::min(experts,8);
                if(variant!=5) idx[0]=-1;
                if(variant==3) idx[1]=255;
                if(variant==2 || variant==3) {
                    const int channels=variant==3?rows:1;
                    scale=channels==1 ? ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,experts)
                                      : ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,channels,experts);
                    for(int i=0;i<channels*experts;++i) static_cast<float *>(scale->data)[i]=float(i%7+1)*0.125f;
                }
            }
            auto y=route?ggml_mul_mat_id_ext(ctx.get(),w,x,ids,scale,nullptr):ggml_mul_mat(ctx.get(),w,x);
            auto g=ggml_new_graph(ctx.get());
            ggml_build_forward_expand(g,y);
            auto cp=ggml_graph_plan(g,nt,pool.get());
            std::vector<uint8_t> work(cp.work_size);
            cp.work_data=work.data();
            nx_weight_stats_v1 ref{}, fast{};
            nx_dag_stats_v1 info{};
            CHECK(mode(pool.get(),1,&ref)==1 && ggml_graph_compute(g,&cp)==GGML_STATUS_SUCCESS);
            std::vector<float> control(ggml_nelements(y));
            std::memcpy(control.data(),y->data,control.size()*4);
            std::memset(y->data,0xff,control.size()*4);
            CHECK(mode(pool.get(),2,&fast)==2);
            attach(pool.get(),&info);
            CHECK(ggml_graph_compute(g,&cp)==GGML_STATUS_SUCCESS);
            CHECK(!std::memcmp(control.data(),y->data,control.size()*4));
            CHECK(fast.calls==1 && fast.completed_discrepancies==0);
            ++graphs; exact+=int(control.size());
            if(!route) {
                CHECK(!info.planned);
                if(info.pair_dot_rows) {
                    CHECK(info.pair_dot_rows==18 && info.pair_avoided_input_bytes==uint64_t(9*n*4));
                    ++paired;
                }
            } else if(variant==1 || variant==5) {
                CHECK(!info.planned); ++skipped;
            } else {
                CHECK(info.planned==1 && info.workspace<=cp.work_size && info.masked==1);
                CHECK(info.logical_slots==uint64_t(picks*positions-1));
                CHECK(info.current_bytes<info.prior_bytes && info.current_elements<info.prior_elements);
                CHECK(info.expanded_slots==info.direct+info.shared && !info.paths[0]);
                CHECK(info.paths[1]*2+info.paths[2]*3+info.direct==info.logical_slots);
                ++grouped; planned+=int(info.planned);
                idx[0]=experts;
                CHECK(ggml_graph_compute(g,&cp)==GGML_STATUS_FAILED);
                idx[0]=-1;
                CHECK(ggml_graph_compute(g,&cp)==GGML_STATUS_SUCCESS);
                CHECK(!std::memcmp(control.data(),y->data,control.size()*4));++recovered;
            }
            CHECK(mode(pool.get(),0,nullptr)==0);
        }
    }
    CHECK(planned==32 && grouped==32 && recovered==32 && skipped==16);
    std::printf("DAG: %d graphs, %d bit-exact F32 outputs; %d grouped, %d fallback, %d recoveries, %d paired dense\n",
                graphs,exact,grouped,skipped,recovered,paired);
    return 0;
}

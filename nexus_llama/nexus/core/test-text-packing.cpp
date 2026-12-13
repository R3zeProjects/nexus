#include "llama-batch.h"
#include "nexus-text-batch.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

// This compares the two *host* preparation paths, without a model, token
// generation or the inference graph. The old path matches Flow 0.7's loop.
namespace {
constexpr int N=64;
using IDs=std::array<llama_token,N>;
void need(bool good) {
    if (!good) throw std::runtime_error("text packing invariant");
}
void old_pack(llama_batch_ext & b, const IDs & ids, int count, int start, bool last) {
    llama_batch_ext_clear(&b);
    for (int i=0;i<count;++i) {
        const auto row=llama_batch_ext_add_token(&b,0,ids[i]);
        const llama_pos pos=start+i;
        need(row>=0 && llama_batch_ext_set_pos(&b,row,&pos));
    }
    if (last) need(llama_batch_ext_set_output_logits(&b,count-1,true));
}
void same(const llama_batch_ext & a, const llama_batch_ext & b) {
    need(a.tokens.size()==b.tokens.size() && b.span_types.empty() && b.embd.empty() &&
         b.state.empty() && !b.n_embd);
    for (size_t j=0;j<a.tokens.size();++j) {
        const auto & x=a.tokens[j];
        const auto & y=b.tokens[j];
        need(x.id==y.id && x.pos==y.pos && x.seq_ids==y.seq_ids && x.output==y.output &&
             x.has_state==y.has_state && x.has_embd==y.has_embd &&
             x.embd_row==y.embd_row && x.state_row==y.state_row &&
             x.span==y.span && x.attn_scope==y.attn_scope &&
             x.state_off==y.state_off && x.embd_off==y.embd_off);
    }
}
}
int main(int argc, char ** argv) {
    IDs ids{};
    for (int i=0;i<N;++i) ids[i]=(77+i*991)%10000;
    llama_batch_ext a(N,8,8,2,nullptr,10000,1), b(N,8,8,2,nullptr,10000,1);
    for (int n : {N,N,1,7,3,N}) {
        for (bool last : {false,true}) {
            old_pack(a,ids,n,511,last);
            need(llama_nexus_pack_text_v1(&b,ids.data(),n,511,last)>=0);
            same(a,b);
        }
    }
    auto & dirty=b.tokens.front();
    dirty.seq_ids.insert(1);
    dirty.span=dirty.attn_scope=7;
    dirty.has_embd=dirty.has_state=true;
    dirty.embd_row=dirty.state_row=1;
    b.state.push_back(1);
    b.embd.push_back(2);
    b.span_types[1]=7;
    need(llama_nexus_pack_text_v1(&b,ids.data(),N,511,true)==N-1);
    same(a,b);
    auto invalid=ids;
    invalid.back()=10000;
    need(llama_nexus_pack_text_v1(&b,invalid.data(),N,0,false)<0);
    need(llama_nexus_pack_text_v1(&b,ids.data(),N+1,0,false)<0);
    need(llama_nexus_pack_text_v1(&b,nullptr,N,0,false)<0);
    need(llama_nexus_pack_text_v1(&b,ids.data(),N,INT32_MAX,false)<0);
    need(llama_nexus_pack_text_v1(&b,ids.data(),N,-1,false)<0);
    same(a,b);
    if (argc!=2 || std::string(argv[1])!="--bench") return 0;
    constexpr int loops=10000;
    auto run=[&](bool fast){
        using namespace std::chrono;
        const auto start=steady_clock::now();
        for (int i=0;i<loops;++i) {
            if (fast) need(llama_nexus_pack_text_v1(&b,ids.data(),N,i,true)==N);
            else old_pack(a,ids,N,i,true);
        }
        return duration_cast<nanoseconds>(steady_clock::now()-start).count();
    };
    (void)run(false); (void)run(true);
    std::cout << "run,first,rows_per_batch,batches,legacy_ns,packed_ns\n";
    for (int rep=0;rep<10;++rep) {
        auto first=run(rep%2);
        auto second=run(!(rep%2));
        same(a,b);
        std::cout << rep << ',' << (rep%2 ? "packed":"legacy") << ',' << N << ',' << loops << ','
                  << (rep%2?second:first) << ',' << (rep%2?first:second) << '\n';
    }
}

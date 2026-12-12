// A real no-alloc GGML context: views, alignment, padding and reset semantics.
#include <ggml-nexus-kv.h>
#include <ggml.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#define VERIFY(x) do { if(!(x)) {std::fprintf(stderr,"failed at %d: %s\n", __LINE__, #x); return 1;} } while(0)

int main() {
    VERIFY(!ggml_nexus_kv_active());
    ggml_nexus_kv_pages_v1 outer{};
    {
        nexus_kv_scope_guard guard(&outer);
        VERIFY(ggml_nexus_kv_active());
        bool isolated=false;
        std::thread other([&] { isolated=!ggml_nexus_kv_active(); });
        other.join();
        VERIFY(isolated);
        {
            nexus_kv_scope_guard disabled(nullptr);
            VERIFY(!ggml_nexus_kv_active());
        }
        VERIFY(ggml_nexus_kv_active());
        for (bool conventional : {false,true}) {
            ggml_nexus_kv_pages_v1 stats{};
            stats.minimum_bytes=conventional?UINT64_MAX:0;
            nexus_kv_scope_guard inner(&stats);
            auto * ctx=ggml_init({1u<<20,nullptr,true});
            VERIFY(ctx);
            auto * t=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,130,1024,8);
            auto * view=ggml_view_2d(ctx,t,130,2,t->nb[1],t->nb[2]);
            auto * odd=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,37);
            auto * buf=ggml_nexus_alloc_zeroed_cpu_kv(ctx);
            VERIFY(buf && ggml_backend_buffer_get_type(buf)==ggml_backend_cpu_buffer_type());
            const size_t n=ggml_backend_buffer_get_size(buf);
            auto * base=static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf));
            VERIFY(base && t->data==base && view->data==base+t->nb[2]);
            VERIFY(ggml_nbytes(t)+ggml_nbytes(odd)<=n);
            VERIFY(stats.mapped_bytes+stats.fallback_bytes==n);
#if defined(_WIN32) || defined(__linux__)
            VERIFY(conventional ? stats.fallback_bytes==n : stats.mapped_bytes==n);
#endif
#if defined(__linux__)
            if (!conventional) {
                const auto page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
                std::vector<unsigned char> flags((n+page-1)/page);
                if (mincore(base,n,flags.data())==0) {
                    size_t resident=0;
                    for(auto flag:flags) resident+=flag&1;
                    VERIFY(resident==0);
                    std::printf("Fresh untouched mapping: %zu / %zu resident pages\n",resident,flags.size());
                }
            }
#endif
            for(size_t i=0;i<n;++i) VERIFY(base[i]==0);
            const float p[]={1.25f,-2.0f,0.0f};
            ggml_backend_tensor_set(view,p,0,sizeof(p));
            VERIFY(!std::memcmp(base+t->nb[2],p,sizeof(p)));
            ggml_backend_buffer_clear(buf,0x5a);
            for(size_t i=0;i<n;++i) VERIFY(base[i]==0x5a);
            ggml_backend_buffer_clear(buf,0);
            for(size_t i=0;i<n;++i) VERIFY(base[i]==0);
            ggml_backend_tensor_set(odd,p,0,sizeof(p));
            float out[3]={};
            ggml_backend_tensor_get(odd,out,0,sizeof(out));
            VERIFY(!std::memcmp(p,out,sizeof(p)));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        VERIFY(outer.mapped_bytes==0 && outer.fallback_bytes==0);
    }
    VERIFY(!ggml_nexus_kv_active());
    std::puts("KV pages: private scopes, untouched capacity, fallback, view, padding, clear and reuse passed");
}

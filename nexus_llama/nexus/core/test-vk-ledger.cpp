#include "nexus-ledger.hpp"
#include "nexus-staging.hpp"
#include "q5-window.hpp"
#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>
#include <cstdio>

#define TEST(v) do { if (!(v)) { std::fprintf(stderr, "failed: %s\n", #v); return 1; } } while (0)
int main() {
    TEST(!nxvk::q5_window(0,8,false,UINT64_MAX).bytes);
    TEST(!nxvk::q5_window(257,8,false,UINT64_MAX).bytes);
    TEST(!nxvk::q5_window(UINT32_MAX,8,false,UINT64_MAX).bytes);
    TEST(!nxvk::q5_window(256,0,true,UINT64_MAX).bytes);
    for (bool verify:{true,false}) {
        for (auto width:{256u,1024u,4864u,16384u}) {
            const auto one=nxvk::q5_window(width,1,verify,UINT64_MAX);
            TEST(!nxvk::q5_window(width,1,verify,one.bytes-1).bytes);
            for (auto n:{1u,7u,8u,96u,65535u,UINT32_MAX}) {
                const auto p=nxvk::q5_window(width,n,verify,UINT64_MAX);
                const auto & a=p.layout;
                TEST(a.rows>0 && a.rows<=n && a.cols==3 && a.width==width);
                TEST(a.activation==44ull*(width/256)*a.rows);
                TEST(a.row_id==a.activation+width*a.cols);
                TEST(a.result==a.row_id+a.rows && a.decoded==a.result+a.rows*a.cols);
                TEST(p.bytes==4ull*(a.decoded+(verify?uint64_t(a.rows)*width:0)));
                TEST(nxvk::q5_window(width,n,verify,p.bytes).layout.rows==a.rows);
                TEST(nxvk::q5_window(width,n,verify,p.bytes-1).layout.rows==a.rows-1);
            }
        }
    }
    TEST(!nxvk::staging_window({}));
    TEST(nxvk::staging_window({64u<<20,32u<<20,0,0,0})==(4u<<20));
    TEST(nxvk::staging_window({0,UINT64_MAX,0,0,0})==(8u<<20));
    TEST(nxvk::staging_window({1,0,0,0,0})==4096);
    for (size_t w:{1u,11u,32u,33u,65u}) for (size_t n:{1u,3u,9u,41u}) {
        for (size_t a:{0u,4u}) for (size_t b:{0u,8u}) {
            size_t pos=0;
            bool valid=true;
            const auto part=[&](size_t t,size_t h,size_t width,size_t count,size_t st,size_t sh) {
                valid &= width && count && width*count<=32;
                for (size_t r=0;r<count;r++) for (size_t x=0;x<width;x++,pos++) {
                    valid &= t+r*st+x==(pos/w)*(w+a)+pos%w;
                    valid &= h+r*sh+x==(pos/w)*(w+b)+pos%w;
                }
            };
            TEST(!nxvk::split_staging(0,w,n,w+a,w+b,part));
            TEST(nxvk::split_staging(32,w,n,w+a,w+b,part)==(w*n>32));
            TEST(valid && pos==(w*n>32?w*n:0));
        }
    }
    try {
        nxvk::split_staging(32,64,2,SIZE_MAX,64,[](size_t,size_t,size_t,size_t,size_t,size_t){});
        return 1;
    } catch (const std::overflow_error &) {}
    nxvk::Ledger l({128,64,NXVK_LOCAL,NXVK_COMPUTE,8});
    TEST(!nxvk::tile_rows(128<<20,0,896));
    TEST(!nxvk::tile_rows(128<<20,1<<20,896));
    TEST(!nxvk::tile_rows(128<<20,UINT64_MAX,896));
    const auto rows = nxvk::tile_rows(128<<20,952,896);
    TEST(rows && rows%256==0 && rows*952 <= (64u<<20));
    TEST(!l.enable_head(0) && !l.enable_head(33) && l.enable_head(8) && !l.enable_head(8));
    l.tiled(3);
    TEST(l.head().tiles==3 && l.head().tiled_matrices==1 && l.head().output_rows==8);
    bool called = false;
    TEST(l.allocate(2,31,true,96,[]{}));
    TEST(!l.allocate(1,1,true,33,[&]{called=true;}));
    TEST(!called);
    TEST(l.allocate(1,1,true,32,[]{}));
    TEST(l.allocate(0,0,false,64,[]{}));
    TEST(!l.allocate(0,0,false,UINT64_MAX,[]{}));
    TEST(l.read().heaps[2].memory_types == (1u<<31));
    l.release(2,96); l.release(1,32); l.release(0,64);
    try {
        l.allocate(1,1,true,64,[]{throw std::runtime_error("driver failure");});
        return 1;
    } catch (const std::runtime_error &) {}
    TEST(l.read().live[1] == 0 && l.read().peak[1] == 128);
    std::vector<std::thread> threads;
    std::atomic<int> count{0};
    for (int i=0; i<16; ++i) {
        threads.emplace_back([&]{ if (l.allocate(2,5,true,32,[]{})) ++count; });
    }
    for (auto & t:threads) t.join();
    TEST(count == 4 && l.read().heaps[2].rejections == 12);
    for (int i=0;i<4;i++) l.release(2,32);
    l.submit(true);
    l.submit(false);
    const auto u=l.read();
    TEST(u.live[1]==0 && u.live[0]==0 && u.heaps[2].allocations==u.heaps[2].frees);
    TEST(u.compute_submits==1 && u.transfer_submits==1);
}

#include "nexus-ledger.hpp"
#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>
#include <cstdio>

#define TEST(v) do { if (!(v)) { std::fprintf(stderr, "failed: %s\n", #v); return 1; } } while (0)
int main() {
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

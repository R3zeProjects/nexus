#include "expert-window.hpp"
#include <cstdio>
#include <vector>
#include <string>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("expert admission invariant");
}
int main() {
#if defined(_WIN32) || defined(__unix__) || defined(__APPLE__)
#ifdef _WIN32
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const size_t stride=si.dwAllocationGranularity;
    const size_t page=si.dwPageSize;
#else
    const auto stride=size_t(sysconf(_SC_PAGESIZE));
    const auto page=stride;
#endif
    std::vector<uint8_t> region(stride*12);
    for (size_t i=0;i<4;i++) region[stride*i+4]=uint8_t(i+1);
#ifdef _WIN32
    HANDLE section=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,DWORD(region.size()),nullptr);
    check(section!=nullptr);
    void * ptr=MapViewOfFile(section,FILE_MAP_WRITE,0,0,region.size());
    check(ptr!=nullptr);
    std::memcpy(ptr,region.data(),region.size());
    check(UnmapViewOfFile(ptr)!=0);
    const auto fd=reinterpret_cast<intptr_t>(section);
#else
    FILE * tmp=std::tmpfile();
    check(tmp && std::fwrite(region.data(),1,region.size(),tmp)==region.size() && !std::fflush(tmp));
    const auto fd=fileno(tmp);
#endif
    {
        // A 3-page, unaligned heavyweight coexists with a rotating 1-page
        // working set. Merely protecting the heavyweight must not count as a hit.
        nx::ExpertWindow anchor({region.data(),region.size(),fd},4*page,true);
        ggml_tensor t{};
        t.type=GGML_TYPE_F32; t.ne[0]=4; t.ne[2]=t.ne[3]=1;
        t.nb[0]=4; t.nb[1]=16;
        auto get_dense=[&](size_t block,size_t rows,size_t lead=0) {
            t.data=region.data()+block*stride+lead;
            t.ne[1]=int64_t(rows);
            t.nb[2]=16*rows;
            return nx::ExpertWindow::dense_lookup(&anchor,&t);
        };
        check(get_dense(0,2*page/16,4) && anchor.status()["anchor_charged_bytes"]==3*page);
        for (size_t block=3;block<8;++block) check(get_dense(block,1));
        check(anchor.status()["hits"]==0 && anchor.status()["anchor_hits"]==0);
        check(get_dense(0,2*page/16,4) && anchor.status()["anchor_hits"]==1);
        check(!get_dense(0,1,4) && anchor.dense_error()=="dense_window_alias");
        check(get_dense(0,2*page/16,4) && anchor.status()["anchor_hits"]==2);
        // Exactly half the budget cannot be the new anchor.
        check(get_dense(3,2*page/16) && anchor.status()["anchor_charged_bytes"]==0);
        check(anchor.status()["anchor_fallbacks"]==1);
        check(get_dense(5,4*page/16) && anchor.status()["live_bytes"]==4*page);
        const auto opened=anchor.status()["opened"];
        check(!get_dense(0,4*page/16,4) && anchor.status()["opened"]==opened);
        check(get_dense(5,4*page/16) && anchor.status()["anchor_hits"]==3);
        check(get_dense(0,3*page/16) && anchor.status()["anchor_fallbacks"]==2);
        auto a=anchor.status();
        check(a["opened_charged_bytes"].get<uint64_t>()-a["evicted_charged_bytes"].get<uint64_t>()==a["live_bytes"]);
        check(a["peak_bytes"]==4*page && a["anchor_bytes"]==3*page);
        nx::ExpertWindow cache({region.data(),region.size(),fd},2*page);
        ggml_tensor w{}, ids{};
        w.type=GGML_TYPE_F32;
        w.data=region.data()+4;
        w.ne[0]=4; w.ne[1]=1; w.ne[2]=4;
        w.nb[0]=4; w.nb[1]=16; w.nb[2]=stride;
        ids.type=GGML_TYPE_I32;
        ids.ne[1]=1;
        ids.nb[0]=4;
        auto get=[&](std::initializer_list<int32_t> list) {
            ids.ne[0]=list.size();
            ids.nb[1]=4*list.size();
            ids.data=const_cast<int32_t *>(list.begin());
            return nx::ExpertWindow::lookup(&cache,&w,&ids);
        };
        auto r=get({0,-1,1,1});
        check(r && r[0][0]==1 && r[1][0]==2 && !r[2] && !r[3]);
        check(!get({2,3,1,2}) && std::string(cache.last_error())=="expert_window_too_small");
        auto stats=cache.status();
        check(stats["admission_rejections"]==1 && stats["opened"]==2 &&
              stats["evicted"]==0 && stats["product_peak_required_bytes"]==3*page);
        check(!get({0,2,4}) && std::string(cache.last_error())=="expert_window_router");
        r=get({1,0});
        check(r && r[0][0]==1 && r[1][0]==2 && cache.status()["hits"]==2);
        r=get({2,1});
        check(r && r[2][0]==3 && r[1][0]==2 && !r[0] && cache.status()["evicted"]==1);
        nx::ExpertWindow dense({region.data(),region.size(),fd},page);
        check(!nx::ExpertWindow::dense_lookup(&dense,&w));
        check(dense.dense_error()=="dense_window_layout");
        w.ne[2]=w.ne[3]=1;
        auto d=nx::ExpertWindow::dense_lookup(&dense,&w);
        check(d && d[0]==1);
        w.data=region.data()+stride+4;
        d=nx::ExpertWindow::dense_lookup(&dense,&w);
        check(d && d[0]==2 && dense.status()["evicted"]==1);
        w.ne[1]=page/16;
        check(!nx::ExpertWindow::dense_lookup(&dense,&w));
        check(dense.dense_error()=="dense_window_too_small:min_bytes="+std::to_string(page*2));
        check(dense.status()["admission_rejections"]==1 && dense.status()["peak_bytes"]==page);
        w.data=region.data()+4;
        // A non-page-aligned view one page long spans two pages.
        w.ne[2]=3; w.ne[1]=page/16;
        check(!get({0,2}) && cache.status()["product_peak_required_bytes"]==4*page);
        check(cache.status()["peak_bytes"]==2*page && cache.status()["opened"]==3);

        // Scan-resistant retention: cyclic 6-block sweep over a 4-block dense
        // anchor window must keep hits > 0 instead of 0%-hit LRU thrashing.
        nx::ExpertWindow cyclic({region.data(),region.size(),fd},4*page,true);
        for (int pass=0;pass<3;++pass) {
            for (size_t blk=0;blk<6;++blk) {
                t.data=region.data()+blk*stride;
                t.ne[1]=int64_t(page/16);
                t.nb[2]=page;
                check(nx::ExpertWindow::dense_lookup(&cyclic,&t)!=nullptr);
            }
        }
        check(cyclic.status()["hits"].get<uint64_t>()>=6);
    }
#ifdef _WIN32
    check(CloseHandle(section)!=0);
#else
    check(!std::fclose(tmp));
#endif
#endif
}

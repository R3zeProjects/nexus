// Manual integration test for the production ggml-vulkan transfer paths.
// No model is loaded. A Vulkan backend (not a platform SDK alone) is needed.
#include <ggml-backend.h>
#include <ggml-vulkan.h>
#include <ggml-nexus-vk.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using JSON=nlohmann::json;
static void check(bool ok,const char * why) { if (!ok) throw std::runtime_error(why); }
int main(int argc,char ** argv) try {
    check(argc==3 || (argc==4 && std::string(argv[3])=="sync"),
          "usage: nexus-vk-staging-check GGML_VK_INDEX observe|64|32 [sync]");
    const bool sync=argc==4;
    const auto index=std::stoul(argv[1]);
    const std::string mode=argv[2];
    check(mode=="observe" || mode=="64" || mode=="32","bad limit");
    constexpr size_t MiB=1u<<20;
    const uint64_t cap=mode=="observe"?0:std::stoul(mode)*MiB;
    auto reg=ggml_backend_vk_reg();
    check(reg && index<ggml_backend_reg_dev_count(reg),"missing Vulkan device");
    const auto dev=ggml_backend_reg_dev_get(reg,index);
    auto configure=reinterpret_cast<nxvk_configure_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_vk_configure_v1"));
    auto read=reinterpret_cast<nxvk_read_v1>(ggml_backend_reg_get_proc_address(reg,"ggml_nexus_vk_read_v1"));
    const nxvk_policy_v1 policy{cap,cap,NXVK_LOCAL,NXVK_COMPUTE,0};
    check(configure && read && configure(dev,&policy),"missing or active Vulkan policy");
    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    check(bool(backend),"backend initialization failed");
    auto snapshot=[&] {
        nxvk_usage_v1 s{};
        check(read(dev,&s),"missing memory ledger");
        uint64_t alloc=0,frees=0,rejections=0;
        for (const auto & heap:s.heaps) {
            alloc+=heap.allocations;frees+=heap.frees;rejections+=heap.rejections;
        }
        check(!cap || (s.peak[0]<=cap && s.peak[1]<=cap),"heap limit bypassed");
        return JSON{{"live_local",s.live[1]},{"peak_local",s.peak[1]},
                    {"live_nonlocal",s.live[0]},{"peak_nonlocal",s.peak[0]},
                    {"allocations",alloc},{"frees",frees},{"rejections",rejections},
                    {"compute_submits",s.compute_submits},{"transfer_submits",s.transfer_submits}};
    };
    const size_t bytes=24*MiB+32768;
    JSON result={{"scope","ggml-vulkan tensor transfer; not inference or physical VRAM"},
                 {"api",sync?"sync":"async"},{"device",ggml_backend_dev_description(dev)},{"local_limit",cap},{"nonlocal_limit",cap},
                 {"payload_bytes",bytes},{"before",snapshot()}};
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({65536,nullptr,true}),ggml_free);
    check(bool(ctx),"context allocation failed");
    auto * t=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I32,bytes/4);
    auto buft=ggml_backend_get_default_buffer_type(backend.get());
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_buft_alloc_buffer(buft,bytes),ggml_backend_buffer_free);
    check(buffer && ggml_backend_tensor_alloc(buffer.get(),t,ggml_backend_buffer_get_base(buffer.get()))==GGML_STATUS_SUCCESS,
          "tensor allocation failed");
    result["tensor"]=snapshot();
    std::vector<uint32_t> input(bytes/4),output(bytes/4),expected(bytes/4);
    for (size_t i=0;i<input.size();i++) input[i]=uint32_t(i)*2654435761u;
    const auto start=std::chrono::steady_clock::now();
    const auto read_all=[&] {
        if (sync) ggml_backend_tensor_get(t,output.data(),0,bytes);
        else ggml_backend_tensor_get_async(backend.get(),t,output.data(),0,bytes);
        ggml_backend_synchronize(backend.get());
    };
    if (sync) ggml_backend_tensor_set(t,input.data(),0,bytes);
    else ggml_backend_tensor_set_async(backend.get(),t,input.data(),0,bytes);
    read_all();
    result["roundtrip_ms"]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    check(input==output,"contiguous mismatch");
    result["roundtrip"]=snapshot();
    expected=input;
    // Distinct tensor and host offsets/strides; include a row wider than
    // the staging window and a tail shorter than a full slice.
    const auto strided=[&](size_t width, size_t count) {
        const size_t tensor=width+20,host=width+36,offset=128;
        for (size_t i=0;i<input.size();i++) input[i]^=0x5aa5f00du+uint32_t(i);
        for (size_t r=0;r<count;r++)
            std::memcpy(reinterpret_cast<char *>(expected.data())+offset+r*tensor,
                        reinterpret_cast<char *>(input.data())+r*host,width);
        if (sync) ggml_backend_tensor_set_2d(t,input.data(),offset,width,count,tensor,host);
        else ggml_backend_tensor_set_2d_async(backend.get(),t,input.data(),offset,width,count,tensor,host);
        read_all();
        check(expected==output,"strided write or padding mismatch");
        std::fill(output.begin(),output.end(),0);
        if (sync) ggml_backend_tensor_get_2d(t,output.data(),offset,width,count,tensor,host);
        else ggml_backend_tensor_get_2d_async(backend.get(),t,output.data(),offset,width,count,tensor,host);
        ggml_backend_synchronize(backend.get());
        for (size_t r=0;r<count;r++) {
            check(std::memcmp(reinterpret_cast<char *>(output.data())+r*host,
                              reinterpret_cast<char *>(input.data())+r*host,width)==0,"strided read mismatch");
            for (size_t j=width;j<host;j+=4) check(!output[(r*host+j)/4],"host padding overwritten");
        }
        for (size_t j=count*host/4;j<output.size();j++) check(!output[j],"host tail overwritten");
    };
    strided(3*MiB+12,7);
    strided(9*MiB+28,2);
    result["after_strides"]=snapshot();
    buffer.reset();
    backend.reset();
    result["released"]=snapshot();
    const bool restored=result["released"]["live_local"]==result["before"]["live_local"] &&
                        result["released"]["live_nonlocal"]==result["before"]["live_nonlocal"];
    result["live_restored"]=restored;
    // Unbounded synchronous devices may retain their scratch after backend
    // destruction. Report it, do not mislabel it as a bounded release.
    const bool within_baseline=result["released"]["live_local"]<=result["before"]["live_local"] &&
                               result["released"]["live_nonlocal"]<=result["before"]["live_nonlocal"];
    result["bit_exact"]=true;
    result["retained_extra_storage"]=!within_baseline;
    std::cout<<result.dump(2)<<'\n';
    return (!sync || cap) && !within_baseline ? 2 : 0;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

// An isolated shader probe, deliberately NOT the model backend. No device
// weights, activation or model content are persisted by this program.
#include <ggml-cpu.h>
#include <gguf.h>
#include <nlohmann/json.hpp>
#include <vulkan/vulkan.h>

#include "q5-window.hpp"
#include "../../ggml/src/ggml-vulkan/nexus-ledger.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using JSON=nlohmann::json;
static void check(bool valid,const char * why) { if (!valid) throw std::runtime_error(why); }
static void vk_checked(VkResult r) {
    if (r!=VK_SUCCESS) throw std::runtime_error("Vulkan status "+std::to_string(int(r)));
}
static float as_float(uint32_t x) { float result; std::memcpy(&result,&x,4); return result; }
static uint32_t bits(float x) { uint32_t result; std::memcpy(&result,&x,4); return result; }
using Layout=nxvk::Q5Layout;
using Clock=std::chrono::steady_clock;
static double since(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

// This checks the contract of our own build products, not arbitrary modules.
// In particular an older shader must NEVER write past the compact buffer.
static void check_shader(const std::vector<uint32_t> & code,bool wide,bool compact) {
    check(code.size()>=5,"truncated SPIR-V");
    bool verify_id=false,float64=false;
    for (size_t i=5;i<code.size();) {
        uint32_t n=code[i]>>16,op=code[i]&65535;
        check(n && n<=code.size()-i,"invalid SPIR-V instruction");
        // OpDecorate SpecId 724; OpCapability Float64.
        verify_id|=op==71 && n==4 && code[i+2]==1 && code[i+3]==724;
        float64|=op==17 && n==2 && code[i+1]==10;
        i+=n;
    }
    check(verify_id || !compact,"compact mode requires the matching window shader");
    check(wide==float64,"--wide must match the shader variant");
}

struct Device {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    uint32_t family=0, type=0;
    VkBuffer buffer{};
    VkDeviceMemory allocation{};
    VkDescriptorSetLayout bindings{};
    VkDescriptorPool descriptors{};
    VkDescriptorSet set{};
    VkShaderModule shader{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkCommandPool commands{};
    VkFence fence{};
    void * mapping=nullptr;
    bool pending=false;
    VkDeviceSize allocated=0;
    nxvk::Ledger ledger;
    bool local=false,budget_ext=false;
    JSON controls=nullptr;
    JSON before_budget=nullptr;
    uint32_t heap=0;
    explicit Device(uint64_t budget) : ledger({budget,budget,NXVK_AUTO,NXVK_COMPUTE,0}) {}
    void release_storage() {
        if (mapping) {vkUnmapMemory(device,allocation);mapping=nullptr;}
        if (buffer) {vkDestroyBuffer(device,buffer,nullptr);buffer=VK_NULL_HANDLE;}
        if (allocation) {
            vkFreeMemory(device,allocation,nullptr);
            allocation=VK_NULL_HANDLE;
            ledger.release(heap,allocated);
        }
    }
    // EXT_memory_budget is a driver estimate, not the physical resident set.
    JSON heap_budget() const {
        if (!budget_ext) return nullptr;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 m{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        m.pNext=&b;
        vkGetPhysicalDeviceMemoryProperties2(physical,&m);
        return {{"usage_bytes",b.heapUsage[heap]},{"budget_bytes",b.heapBudget[heap]}};
    }
    Device(const Device &)=delete;
    Device & operator=(const Device &)=delete;
    ~Device() {
        if (device) {
            if (pending) vkDeviceWaitIdle(device);
            if (fence) vkDestroyFence(device,fence,nullptr);
            if (commands) vkDestroyCommandPool(device,commands,nullptr);
            if (pipeline) vkDestroyPipeline(device,pipeline,nullptr);
            if (shader) vkDestroyShaderModule(device,shader,nullptr);
            if (layout) vkDestroyPipelineLayout(device,layout,nullptr);
            if (descriptors) vkDestroyDescriptorPool(device,descriptors,nullptr);
            if (bindings) vkDestroyDescriptorSetLayout(device,bindings,nullptr);
            release_storage();
            vkDestroyDevice(device,nullptr);
        }
        if (instance) vkDestroyInstance(instance,nullptr);
    }
    nxvk::Q5Window init(uint32_t ordinal,uint32_t width,uint32_t max_rows,
                        const std::vector<uint32_t> & code,bool wide,bool compact,bool require_local) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName="Nexus strict Q5_K probe";
        app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&app;
        vk_checked(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t n=0;
        vk_checked(vkEnumeratePhysicalDevices(instance,&n,nullptr));
        check(ordinal<n,"device index unavailable");
        std::vector<VkPhysicalDevice> list(n);
        vk_checked(vkEnumeratePhysicalDevices(instance,&n,list.data()));
        check(ordinal<n,"device disappeared");
        physical=list[ordinal];
        vkGetPhysicalDeviceProperties(physical,&props);
        vkGetPhysicalDeviceMemoryProperties(physical,&memory);
        check(props.apiVersion>=VK_API_VERSION_1_1 && props.limits.maxComputeWorkGroupCount[1]>=3 &&
              props.limits.maxComputeWorkGroupInvocations>=64 && props.limits.maxComputeWorkGroupSize[0]>=64,
              "device cannot execute the test geometry");
        vk_checked(vkEnumerateDeviceExtensionProperties(physical,nullptr,&n,nullptr));
        std::vector<VkExtensionProperties> ext(n);
        vk_checked(vkEnumerateDeviceExtensionProperties(physical,nullptr,&n,ext.data()));
        const auto has=[&](const char * name) {
            return std::any_of(ext.begin(),ext.end(),[&](const VkExtensionProperties & e) {
                return !std::strcmp(e.extensionName,name);
            });
        };
        budget_ext=has("VK_EXT_memory_budget");
        controls={{"khr_shader_fma_advertised",has("VK_KHR_shader_fma")},{"khr_shader_fma_used",false},
                  {"float32",nullptr}};
        if (props.apiVersion>=VK_API_VERSION_1_2 || has("VK_KHR_shader_float_controls")) {
            VkPhysicalDeviceFloatControlsProperties c{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
            VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p.pNext=&c;
            vkGetPhysicalDeviceProperties2(physical,&p);
            controls["float32"]={{"denorm_preserve",bool(c.shaderDenormPreserveFloat32)},
                {"denorm_flush_to_zero",bool(c.shaderDenormFlushToZeroFloat32)},
                {"round_to_nearest_even",bool(c.shaderRoundingModeRTEFloat32)},
                {"round_towards_zero",bool(c.shaderRoundingModeRTZFloat32)},
                {"signed_zero_inf_nan_preserve",bool(c.shaderSignedZeroInfNanPreserveFloat32)}};
        }
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&n,nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&n,families.data());
        for (;family<n;family++) if (families[family].queueCount && (families[family].queueFlags&VK_QUEUE_COMPUTE_BIT)) break;
        check(family<n,"missing compute queue");
        float priority=1.0f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex=family; q.queueCount=1; q.pQueuePriorities=&priority;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dc.pQueueCreateInfos=&q; dc.queueCreateInfoCount=1;
        VkPhysicalDeviceFeatures supported{},enabled{};
        vkGetPhysicalDeviceFeatures(physical,&supported);
        check(!wide || supported.shaderFloat64,"no shaderFloat64 for widened intermediate audit");
        enabled.shaderFloat64=wide?VK_TRUE:VK_FALSE;
        dc.pEnabledFeatures=&enabled;
        vk_checked(vkCreateDevice(physical,&dc,nullptr,&device));
        vkGetDeviceQueue(device,family,0,&queue);
        const uint64_t cap=ledger.policy.local_limit;
        const uint64_t limit=std::min<uint64_t>(props.limits.maxStorageBufferRange,cap?cap:UINT64_MAX);
        max_rows=std::min(max_rows,props.limits.maxComputeWorkGroupCount[0]);
        nxvk::Q5Window window{};
        VkMemoryRequirements req{};
        for (;;) {
            window=nxvk::q5_window(width,max_rows,!compact,limit);
            check(window.bytes!=0,"budget or descriptor range cannot hold one Q5_K row plus activations");
            VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bc.size=window.bytes;bc.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;bc.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
            vk_checked(vkCreateBuffer(device,&bc,nullptr,&buffer));
            vkGetBufferMemoryRequirements(device,buffer,&req);
            if (!cap || req.size<=cap) break;
            // Descriptor fits, driver padding does not. Do not book a byte
            // until the actual VkMemoryRequirements fit as well.
            vkDestroyBuffer(device,buffer,nullptr);
            buffer=VK_NULL_HANDLE;
            max_rows=window.layout.rows/2;
            check(max_rows!=0,"padded Vulkan allocation exceeds the one-row budget");
        }
        const VkDeviceSize bytes=window.bytes;
        const uint32_t coherent=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        type=memory.memoryTypeCount;
        for (uint32_t t=0;t<memory.memoryTypeCount;t++) {
            const auto & candidate=memory.memoryTypes[t];
            if (!(req.memoryTypeBits&(1u<<t)) || (candidate.propertyFlags&coherent)!=coherent) continue;
            const bool is_local=(memory.memoryHeaps[candidate.heapIndex].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)!=0;
            if (require_local && !is_local) continue;
            type=t;heap=candidate.heapIndex;local=is_local;
            if (local) break;
        }
        check(type<memory.memoryTypeCount,"no compatible host-visible coherent heap");
        allocated=req.size;
        before_budget=heap_budget();
        VkMemoryAllocateInfo mem{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mem.memoryTypeIndex=type;mem.allocationSize=allocated;
        check(ledger.allocate(heap,type,local,allocated,[&]{
            VkDeviceMemory block=VK_NULL_HANDLE;
            vk_checked(vkAllocateMemory(device,&mem,nullptr,&block));
            allocation=block;
        }),"allocation exceeds the configured budget");
        vk_checked(vkBindBufferMemory(device,buffer,allocation,0));
        vk_checked(vkMapMemory(device,allocation,0,bytes,0,&mapping));

        VkDescriptorSetLayoutBinding link{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo dc_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dc_layout.bindingCount=1;dc_layout.pBindings=&link;
        vk_checked(vkCreateDescriptorSetLayout(device,&dc_layout,nullptr,&bindings));
        VkDescriptorPoolSize slots{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1};
        VkDescriptorPoolCreateInfo pc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pc.maxSets=1;pc.poolSizeCount=1;pc.pPoolSizes=&slots;
        vk_checked(vkCreateDescriptorPool(device,&pc,nullptr,&descriptors));
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool=descriptors;alloc.descriptorSetCount=1;alloc.pSetLayouts=&bindings;
        vk_checked(vkAllocateDescriptorSets(device,&alloc,&set));
        VkDescriptorBufferInfo sb{buffer,0,bytes};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.dstSet=set;
        write.descriptorCount=1;write.pBufferInfo=&sb;
        vkUpdateDescriptorSets(device,1,&write,0,nullptr);

        VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mod.codeSize=code.size()*4;mod.pCode=code.data();
        vk_checked(vkCreateShaderModule(device,&mod,nullptr,&shader));
        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Layout)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&push;
        pl.setLayoutCount=1;pl.pSetLayouts=&bindings;
        vk_checked(vkCreatePipelineLayout(device,&pl,nullptr,&layout));
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline_info.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.module=shader;pipeline_info.stage.pName="main";pipeline_info.layout=layout;
        const VkBool32 verify=VK_FALSE;
        const VkSpecializationMapEntry entry{724,0,sizeof(verify)};
        const VkSpecializationInfo spec{1,&entry,sizeof(verify),&verify};
        if (compact) pipeline_info.stage.pSpecializationInfo=&spec;
        vk_checked(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pipeline_info,nullptr,&pipeline));
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.queueFamilyIndex=family;
        vk_checked(vkCreateCommandPool(device,&pool,nullptr,&commands));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk_checked(vkCreateFence(device,&fc,nullptr,&fence));
        return window;
    }

    void execute(const Layout & args) {
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool=commands;alloc.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;alloc.commandBufferCount=1;
        VkCommandBuffer cb;
        vk_checked(vkAllocateCommandBuffers(device,&alloc,&cb));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_checked(vkBeginCommandBuffer(cb,&begin));
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;
        before.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&before,0,nullptr,0,nullptr);
        vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
        vkCmdPushConstants(cb,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),&args);
        vkCmdDispatch(cb,args.rows,args.cols,1);
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;after.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,nullptr,0,nullptr);
        vk_checked(vkEndCommandBuffer(cb));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount=1;submit.pCommandBuffers=&cb;
        vk_checked(vkQueueSubmit(queue,1,&submit,fence));
        pending=true;
        ledger.submit(false);
        vk_checked(vkWaitForFences(device,1,&fence,VK_TRUE,60000000000ull));
        pending=false;
        vk_checked(vkResetFences(device,1,&fence));
        vkFreeCommandBuffers(device,commands,1,&cb);
    }
};

static uint64_t number(const char * text,uint64_t maximum) {
    check(text && *text && std::strspn(text,"0123456789")==std::strlen(text),"invalid numeric option");
    const auto value=std::stoull(text);
    check(value<=maximum,"option out of range");
    return value;
}

int main(int argc,char ** argv) try {
    const auto start=Clock::now();
    check(argc>=4,"usage: nexus-q5-vk-probe MODEL.gguf shader.spv VULKAN_INDEX [--wide] [--compact] "
                  "[--tile-rows N] [--budget-bytes N] [--rows N] [--require-local]");
    const auto idx=uint32_t(number(argv[3],UINT32_MAX));
    bool wide=false,compact=false,require_local=false,sequential=false;
    uint32_t rows=96,tile_rows=96;
    uint64_t cap=0;
    for (int i=4;i<argc;i++) {
        const std::string flag=argv[i];
        if (flag=="--wide") wide=true;
        else if (flag=="--compact") compact=true;
        else if (flag=="--require-local") require_local=true;
        else if (flag=="--tile-rows" && i+1<argc) tile_rows=uint32_t(number(argv[++i],65535));
        else if (flag=="--rows" && i+1<argc) {rows=uint32_t(number(argv[++i],1u<<20));sequential=true;}
        else if (flag=="--budget-bytes" && i+1<argc) {
            cap=number(argv[++i],UINT64_MAX);
            check(cap!=0,"budget must be positive");
        } else throw std::runtime_error("unknown option or missing argument: "+flag);
    }
    check(rows && tile_rows,"rows and tile rows must be positive");
    ggml_cpu_init();
    std::ifstream shader(argv[2],std::ios::binary|std::ios::ate);
    const auto len=std::streamoff(shader.tellg());
    check(len>0 && len<4*1024*1024 && len%4==0,"invalid shader");
    std::vector<uint32_t> spv(size_t(len)/4);
    shader.seekg(0);
    check(bool(shader.read((char *)spv.data(),len)) && spv[0]==0x07230203u,"invalid SPIR-V");
    check_shader(spv,wide,compact);
    ggml_context * raw=nullptr;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> gguf(gguf_init_from_file(argv[1],{true,&raw}),gguf_free);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(raw,ggml_free);
    check(gguf && ctx && ggml_type_size(GGML_TYPE_Q5_K)==176,"GGUF or GGML layout unavailable");
    int64_t chosen=-1;
    const auto source_rows=sequential?rows:256u;
    ggml_tensor * tensor=nullptr;
    for (int64_t j=0;j<gguf_get_n_tensors(gguf.get());j++) {
        if (gguf_get_tensor_type(gguf.get(),j)!=GGML_TYPE_Q5_K) continue;
        auto * t=ggml_get_tensor(ctx.get(),gguf_get_tensor_name(gguf.get(),j));
        if (t && t->ne[0]>=256 && t->ne[0]<=16384 && t->ne[0]%256==0 && t->ne[1]>=source_rows) {
            chosen=j;tensor=t;break;
        }
    }
    check(chosen>=0,"no supported Q5_K matrix");
    const uint32_t width=uint32_t(tensor->ne[0]);
    const uint32_t row_words=44*(width/256);
    std::ifstream model(argv[1],std::ios::binary|std::ios::ate);
    const auto file_size=std::streamoff(model.tellg());
    const uint64_t base=gguf_get_data_offset(gguf.get());
    const uint64_t offset=gguf_get_tensor_offset(gguf.get(),chosen);
    const uint64_t span=4ull*row_words*source_rows;
    check(file_size>=0 && base<=uint64_t(file_size) && offset<=uint64_t(file_size)-base &&
          span<=uint64_t(file_size)-base-offset && span<=gguf_get_tensor_size(gguf.get(),chosen),"missing weight payload");
    model.seekg(std::streamoff(base+offset));

    const double metadata_ms=since(start);
    Device gpu(cap);
    const auto window=gpu.init(idx,width,std::min(tile_rows,rows),spv,wide,compact,require_local);
    Layout config=window.layout;
    // Keep an independent copy only of the bounded input for read-only
    // verification. No CPU mirror of the expanded readback or full tensor.
    std::vector<uint32_t> blob(config.result);
    std::mt19937 gen(31249);
    for (uint32_t i=config.activation;i<config.row_id;i++) {
        const uint32_t r=gen();
        blob[i]=(r&0x807fffffu)|0x3f000000u;
    }
    for (uint32_t r=0;r<config.rows;r++) blob[config.row_id+r]=r;
    auto * mapped=static_cast<uint32_t *>(gpu.mapping);
    std::memcpy(mapped,blob.data(),4ull*config.result);
    const auto decode=ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float;
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    std::vector<float> expanded(width),a(width);
    uint64_t bad_weights=0,bad_tree=0,bad_cpu=0,bad_unfused=0,ggml_vs_tree=0;
    uint64_t hash=14695981039346656037ull;
    double max_err=0,submit_ms=0,first_tile_ms=0;
    const double setup_ms=since(start);
    for (uint32_t first=0;first<rows;first+=window.layout.rows) {
        config.rows=std::min(window.layout.rows,rows-first);
        if (sequential) {
            check(bool(model.read((char *)blob.data(),std::streamsize(4ull*config.rows*row_words))),
                  "failed to read stored rows");
        } else {
            for (uint32_t r=0;r<config.rows;r++) {
                const uint32_t selected=((first+r)*61u+1u)%256u;
                model.seekg(std::streamoff(base+offset+4ull*selected*row_words));
                check(bool(model.read((char *)(blob.data()+r*row_words),4*row_words)),"failed to read selected row");
            }
        }
        // Never reuse a mapped range or command buffer before the previous fence.
        std::memcpy(mapped,blob.data(),4ull*config.rows*row_words);
        std::fill(mapped+config.result,mapped+window.bytes/4,0x7fc00000u);
        const auto dispatch=Clock::now();
        gpu.execute(config);
        submit_ms+=since(dispatch);
        if (!first) first_tile_ms=since(start);
        check(!std::memcmp(mapped,blob.data(),4ull*config.result),"read-only input changed");
        for (uint32_t r=0;r<config.rows;r++) {
            decode(blob.data()+r*row_words,expanded.data(),width);
            if (!compact) for (uint32_t k=0;k<width;k++)
                bad_weights+=uint64_t(bits(expanded[k])!=mapped[config.decoded+r*width+k]);
            for (uint32_t c=0;c<config.cols;c++) {
                float lane[64]={},split[64]={};
                for (uint32_t k=0;k<width;k++) {
                    a[k]=as_float(blob[config.activation+c*width+k]);
                    lane[k%64]=std::fma(expanded[k],a[k],lane[k%64]);
                    volatile float product=expanded[k]*a[k];
                    split[k%64]+=product;
                }
                for (int stride=32;stride>0;stride>>=1)
                    for (int k=0;k<stride;k++) {lane[k]+=lane[k+stride];split[k]+=split[k+stride];}
                float ggml_value;
                dot(width,&ggml_value,0,expanded.data(),0,a.data(),0,1);
                const uint32_t got=mapped[config.result+c*config.rows+r];
                check(std::isfinite(as_float(got)),"nonfinite output");
                for (int b=0;b<32;b+=8) hash=(hash^((got>>b)&255u))*1099511628211ull;
                bad_tree+=uint64_t(bits(lane[0])!=got);
                bad_unfused+=uint64_t(bits(split[0])!=got);
                ggml_vs_tree+=uint64_t(bits(lane[0])!=bits(ggml_value));
                bad_cpu+=uint64_t(bits(ggml_value)!=got);
                max_err=std::max(max_err,std::abs(double(ggml_value)-as_float(got)));
            }
        }
    }
    const auto & memtype=gpu.memory.memoryTypes[gpu.type];
    const bool software=gpu.props.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU;
    const auto charged=gpu.ledger.read().heaps[gpu.heap].live;
    const auto during=gpu.heap_budget();
    gpu.release_storage();
    const auto usage=gpu.ledger.read();
    const auto & heap=usage.heaps[gpu.heap];
    check(charged==gpu.allocated && heap.peak==charged && !heap.live && heap.allocations==1 && heap.frees==1,
          "device memory accounting mismatch");
    JSON result={{"scope","single Q5_K shader with real GGUF weights, synthetic F32 inputs, not model generation or a GPU speed test"},
        {"physical_index",idx},{"device_name",gpu.props.deviceName},{"device_type",int(gpu.props.deviceType)},
        {"cpu_device",software},{"queue_family",gpu.family},{"heap_index",memtype.heapIndex},
        {"memory_type",gpu.type},{"memory_flags",memtype.propertyFlags},{"allocation_bytes",gpu.allocated},
        {"device_local_heap",gpu.local},{"physical_vram_bytes",nullptr},{"memory_budget_bytes",cap},
        {"buffer_bytes",window.bytes},{"heap_live_bytes",charged},{"heap_peak_bytes",heap.peak},
        {"heap_released_live_bytes",heap.live},{"allocations",heap.allocations},{"frees",heap.frees},
        {"heap_driver_estimates",{{"before",gpu.before_budget},{"live",during},{"after",gpu.heap_budget()}}},
        {"float_controls_support",gpu.controls},{"tile_rows",window.layout.rows},{"dispatches",usage.compute_submits},
        {"input_mirror_bytes",4ull*config.result},{"outputs_fnv1a64_le",std::to_string(hash)},
        {"metadata_ms",metadata_ms},{"setup_ms",setup_ms},{"first_tile_ms",first_tile_ms},
        {"submit_and_wait_ms",submit_ms},{"probe_including_cpu_checks_ms",since(start)},
        {"ttft_ms",nullptr},{"tensor",gguf_get_tensor_name(gguf.get(),chosen)},
        {"weight_payload_bytes",4ull*row_words*rows},{"selection",sequential?"sequential":"legacy_gather"},
        {"activation","f32"},{"accumulator","f32"},{"width",width},{"columns",config.cols},
        {"selected_rows",rows},{"input_unchanged",true},{"expanded_checked",compact?0ull:uint64_t(rows)*width},
        {"expanded_bit_mismatch",compact?JSON(nullptr):JSON(bad_weights)},{"dots_checked",rows*config.cols},
        {"shader_variant",wide?"wide_intermediate":"native_fma"},
        {"split_mul_add_tree_bit_mismatch",bad_unfused},{"ggml_vs_fixed_fma_mismatch",ggml_vs_tree},
        {"fixed_fma_tree_bit_mismatch",bad_tree},{"ggml_f32_dot_bit_mismatch",bad_cpu},
        {"ggml_f32_dot_max_abs_error",max_err},{"production_enabled",false},{"tokens_per_second",nullptr}};
    std::cout<<result.dump(2)<<'\n';
    return bad_weights||bad_tree||bad_cpu ? 2 : 0;
} catch(const std::exception & error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}

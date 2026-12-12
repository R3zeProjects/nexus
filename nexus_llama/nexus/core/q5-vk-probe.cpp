// An isolated shader probe, deliberately NOT the model backend. No device
// weights, activation or model content are persisted by this program.
#include <ggml-cpu.h>
#include <gguf.h>
#include <nlohmann/json.hpp>
#include <vulkan/vulkan.h>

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
struct Layout { uint32_t cols, rows, width, activation, row_id, result, decoded; };
static_assert(sizeof(Layout)==7*4 && sizeof(float)==4,"Unexpected F32 layout");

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
    Device()=default;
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
            if (mapping) vkUnmapMemory(device,allocation);
            if (buffer) vkDestroyBuffer(device,buffer,nullptr);
            if (allocation) vkFreeMemory(device,allocation,nullptr);
            vkDestroyDevice(device,nullptr);
        }
        if (instance) vkDestroyInstance(instance,nullptr);
    }
    void init(uint32_t ordinal, VkDeviceSize bytes, const std::vector<uint32_t> & code,bool wide) {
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
        check(props.apiVersion>=VK_API_VERSION_1_1 && props.limits.maxStorageBufferRange>=bytes &&
              props.limits.maxComputeWorkGroupInvocations>=64 && props.limits.maxComputeWorkGroupSize[0]>=64,
              "device cannot execute the test geometry");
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
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bc.size=bytes;bc.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;bc.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        vk_checked(vkCreateBuffer(device,&bc,nullptr,&buffer));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device,buffer,&req);
        const uint32_t coherent=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (;type<memory.memoryTypeCount;type++)
            if ((req.memoryTypeBits&(1u<<type)) && (memory.memoryTypes[type].propertyFlags&coherent)==coherent) break;
        check(type<memory.memoryTypeCount,"probe requires host-visible coherent storage");
        allocated=req.size;
        VkMemoryAllocateInfo mem{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mem.memoryTypeIndex=type;mem.allocationSize=allocated;
        vk_checked(vkAllocateMemory(device,&mem,nullptr,&allocation));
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
        vk_checked(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pipeline_info,nullptr,&pipeline));
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.queueFamilyIndex=family;
        vk_checked(vkCreateCommandPool(device,&pool,nullptr,&commands));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk_checked(vkCreateFence(device,&fc,nullptr,&fence));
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
        vk_checked(vkWaitForFences(device,1,&fence,VK_TRUE,60000000000ull));
        pending=false;
    }
};

int main(int argc,char ** argv) try {
    check(argc==4 || (argc==5 && std::string(argv[4])=="--wide"),
          "usage: nexus-q5-vk-probe MODEL.gguf shader.spv VULKAN_INDEX [--wide]");
    const bool wide=argc==5;
    ggml_cpu_init();
    const unsigned long idx=std::stoul(argv[3]);
    check(idx<=UINT32_MAX,"invalid physical device index");
    std::ifstream shader(argv[2],std::ios::binary|std::ios::ate);
    const auto len=std::streamoff(shader.tellg());
    check(len>0 && len<4*1024*1024 && len%4==0,"invalid shader");
    std::vector<uint32_t> spv(size_t(len)/4);
    shader.seekg(0);
    check(bool(shader.read((char *)spv.data(),len)) && spv[0]==0x07230203u,"invalid SPIR-V");
    ggml_context * raw=nullptr;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> gguf(gguf_init_from_file(argv[1],{true,&raw}),gguf_free);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(raw,ggml_free);
    check(gguf && ctx && ggml_type_size(GGML_TYPE_Q5_K)==176,"GGUF or GGML layout unavailable");
    int64_t chosen=-1;
    Layout config{};
    ggml_tensor * tensor=nullptr;
    for (int64_t j=0;j<gguf_get_n_tensors(gguf.get());j++) {
        if (gguf_get_tensor_type(gguf.get(),j)!=GGML_TYPE_Q5_K) continue;
        auto * t=ggml_get_tensor(ctx.get(),gguf_get_tensor_name(gguf.get(),j));
        if (t && t->ne[0]>=256 && t->ne[0]<=16384 && t->ne[0]%256==0 && t->ne[1]>=256) {
            chosen=j;tensor=t;break;
        }
    }
    check(chosen>=0,"no supported Q5_K matrix");
    config.rows=96;config.cols=3;config.width=uint32_t(tensor->ne[0]);
    const uint32_t row_words=44*(config.width/256);
    config.activation=256*row_words;
    config.row_id=config.activation+config.width*config.cols;
    config.result=config.row_id+config.rows;
    config.decoded=config.result+config.rows*config.cols;
    const uint32_t words=config.decoded+config.rows*config.width;
    const size_t bytes=size_t(words)*4;
    std::vector<uint32_t> blob(words,0x7fc00000);
    std::ifstream model(argv[1],std::ios::binary|std::ios::ate);
    const auto file_size=std::streamoff(model.tellg());
    const uint64_t base=gguf_get_data_offset(gguf.get());
    const uint64_t offset=gguf_get_tensor_offset(gguf.get(),chosen);
    const uint64_t weights=4ull*config.activation;
    check(file_size>=0 && base<=uint64_t(file_size) && offset<=uint64_t(file_size)-base &&
          weights<=uint64_t(file_size)-base-offset && weights<=gguf_get_tensor_size(gguf.get(),chosen),"missing weight payload");
    model.seekg(std::streamoff(base+offset));
    check(bool(model.read((char *)blob.data(),std::streamsize(weights))),"failed to read stored codes");
    std::mt19937 gen(31249);
    for (uint32_t i=config.activation;i<config.row_id;i++) {
        const uint32_t r=gen();
        blob[i]=(r&0x807fffffu)|0x3f000000u; // directly generated, finite F32, no quantizer
    }
    for (uint32_t r=0;r<config.rows;r++) blob[config.row_id+r]=(r*61u+1u)%256u;
    Device gpu;
    gpu.init(uint32_t(idx),bytes,spv,wide);
    std::memcpy(gpu.mapping,blob.data(),bytes);
    gpu.execute(config);
    const auto * returned=static_cast<const uint32_t *>(gpu.mapping);
    check(!std::memcmp(returned,blob.data(),4ull*config.result),"read-only input changed");
    const auto decode=ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float;
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    std::vector<float> expanded(config.width),a(config.width);
    uint64_t bad_weights=0,bad_tree=0,bad_cpu=0,bad_unfused=0,ggml_vs_tree=0;
    double max_err=0;
    for (uint32_t r=0;r<config.rows;r++) {
        const uint32_t row=blob[config.row_id+r];
        decode(blob.data()+row*row_words,expanded.data(),config.width);
        for (uint32_t k=0;k<config.width;k++)
            bad_weights+=uint64_t(bits(expanded[k])!=returned[config.decoded+r*config.width+k]);
        for (uint32_t c=0;c<config.cols;c++) {
            float lane[64]={},split[64]={};
            for (uint32_t k=0;k<config.width;k++) {
                a[k]=as_float(blob[config.activation+c*config.width+k]);
                lane[k%64]=std::fma(expanded[k],a[k],lane[k%64]);
                volatile float product=expanded[k]*a[k];
                split[k%64]+=product;
            }
            for (int stride=32;stride>0;stride>>=1)
                for (int k=0;k<stride;k++) {lane[k]+=lane[k+stride];split[k]+=split[k+stride];}
            float ggml_value;
            dot(config.width,&ggml_value,0,expanded.data(),0,a.data(),0,1);
            const uint32_t got=returned[config.result+c*config.rows+r];
            check(std::isfinite(as_float(got)),"nonfinite output");
            bad_tree+=uint64_t(bits(lane[0])!=got);
            bad_unfused+=uint64_t(bits(split[0])!=got);
            ggml_vs_tree+=uint64_t(bits(lane[0])!=bits(ggml_value));
            bad_cpu+=uint64_t(bits(ggml_value)!=got);
            max_err=std::max(max_err,std::abs(double(ggml_value)-as_float(got)));
        }
    }
    const auto & memtype=gpu.memory.memoryTypes[gpu.type];
    const bool software=gpu.props.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU;
    JSON result={{"scope","single Q5_K shader with real GGUF weights, synthetic F32 inputs, not model generation or a GPU speed test"},
        {"physical_index",idx},{"device_name",gpu.props.deviceName},{"device_type",int(gpu.props.deviceType)},
        {"cpu_device",software},{"queue_family",gpu.family},{"heap_index",memtype.heapIndex},
        {"memory_type",gpu.type},{"memory_flags",memtype.propertyFlags},{"allocation_bytes",gpu.allocated},
        {"tensor",gguf_get_tensor_name(gguf.get(),chosen)},{"weight_payload_bytes",weights},
        {"activation","f32"},{"accumulator","f32"},{"width",config.width},{"columns",config.cols},
        {"selected_rows",config.rows},{"input_unchanged",true},{"expanded_checked",config.rows*config.width},
        {"expanded_bit_mismatch",bad_weights},{"dots_checked",config.rows*config.cols},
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

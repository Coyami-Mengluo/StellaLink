#include "vk_context.h"

namespace stella::vk {

void Context::open(bool graph,uint64_t maxBytes,bool wantStats,Compute mode) {
#ifdef _WIN32
    loadSystemVulkan();
#endif
    limit=maxBytes;
    const bool dense=mode!=Compute::Standard;
    uint32_t api=VK_API_VERSION_1_3;
    if(dense) {
        auto version=reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(nullptr,"vkEnumerateInstanceVersion"));
        check(version && version(&api)==VK_SUCCESS && api>=VK_API_VERSION_1_1,
              "全层计算需要 Vulkan 1.1 或更高版本");
        api=std::min(api,uint32_t(VK_API_VERSION_1_3));
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO,nullptr,"StellaLink",1,nullptr,0,api};
    auto ci=info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ci.pApplicationInfo=&app;
    result(vkCreateInstance(&ci,nullptr,&instance),"vkCreateInstance");
    uint32_t count=0;
    result(vkEnumeratePhysicalDevices(instance,&count,nullptr),"GPU count");
    check(count>0,"No Vulkan device");
    std::vector<VkPhysicalDevice> list(count);
    result(vkEnumeratePhysicalDevices(instance,&count,list.data()),"GPU list");
#ifdef _WIN32
    // Windows hybrid laptops often enumerate the integrated adapter first.
    std::stable_partition(list.begin(),list.end(),[](VkPhysicalDevice hw) {
        VkPhysicalDeviceProperties info{};
        vkGetPhysicalDeviceProperties(hw,&info);
        return info.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    });
#endif
    for(auto hw:list) {
        vkGetPhysicalDeviceProperties(hw,&caps);
#ifdef _WIN32
        if(caps.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
#endif
        if(caps.apiVersion<(dense?VK_API_VERSION_1_1:VK_API_VERSION_1_3)) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(hw,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(hw,&count,families.data());
        for(uint32_t i=0;i<count;i++) {
            auto required=graph?VK_QUEUE_DATA_GRAPH_BIT_ARM:VK_QUEUE_COMPUTE_BIT;
            if(families[i].queueCount && (families[i].queueFlags&required)){
                physical=hw;family=i;break;
            }
        }
        if(physical) break;
    }
    check(physical!=nullptr,dense?"找不到 Vulkan 1.1 计算队列":"Vulkan 1.3 queue unavailable");
    const bool v13Available=std::min(caps.apiVersion,api)>=VK_API_VERSION_1_3;
    vkGetPhysicalDeviceMemoryProperties(physical,&heaps);
#ifdef _WIN32
    auto budget=info<VkPhysicalDeviceMemoryBudgetPropertiesEXT>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
    auto memory=info<VkPhysicalDeviceMemoryProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2);
    uint32_t extCount=0;
    if(vkEnumerateDeviceExtensionProperties(physical,nullptr,&extCount,nullptr)==VK_SUCCESS) {
        std::vector<VkExtensionProperties> available(extCount);
        if(vkEnumerateDeviceExtensionProperties(physical,nullptr,&extCount,available.data())==VK_SUCCESS &&
           std::any_of(available.begin(),available.end(),[](auto &e){
               return !strcmp(e.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
           })) {
            memory.pNext=&budget;
            vkGetPhysicalDeviceMemoryProperties2(physical,&memory);
        }
    }
    uint64_t remaining=0;
    for(uint32_t i=0;i<heaps.memoryHeapCount;i++) {
        if(!(heaps.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        auto bytes=heaps.memoryHeaps[i].size;
        if(memory.pNext && budget.heapBudget[i]) {
            auto used=std::min(budget.heapUsage[i],budget.heapBudget[i]);
            bytes=std::min(bytes,budget.heapBudget[i]-used);
        }
        remaining=std::max(remaining,bytes);
    }
    limit=std::min(limit,remaining*4/5);
    check(limit>=64ull<<20,"可用显存不足");
#endif
    std::vector<const char*> extensions;
    auto v13=info<VkPhysicalDeviceVulkan13Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    auto v12=info<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    auto m5=info<VkPhysicalDeviceMaintenance5FeaturesKHR>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR);
    auto tensor=info<VkPhysicalDeviceTensorFeaturesARM>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM);
    auto graphs=info<VkPhysicalDeviceDataGraphFeaturesARM>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM);
    auto stat=info<VkPhysicalDeviceDataGraphNeuralAcceleratorStatisticsFeaturesARM>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_NEURAL_ACCELERATOR_STATISTICS_FEATURES_ARM);
    if(graph) {
        uint32_t n=0;
        result(vkEnumerateDeviceExtensionProperties(physical,nullptr,&n,nullptr),"Extension count");
        std::vector<VkExtensionProperties> ext(n);
        result(vkEnumerateDeviceExtensionProperties(physical,nullptr,&n,ext.data()),"Extension list");
        auto has=[&](const char *name) {
            return std::any_of(ext.begin(),ext.end(),[&](auto &e){return !strcmp(e.extensionName,name);});
        };
        for(auto name:{"VK_ARM_tensors","VK_ARM_data_graph","VK_KHR_maintenance5","VK_KHR_deferred_host_operations"}) {
            check(has(name),std::string("GPU lacks ")+name);
            extensions.push_back(name);
        }
        if(wantStats && has("VK_ARM_data_graph_neural_accelerator_statistics")) {
            extensions.push_back("VK_ARM_data_graph_neural_accelerator_statistics");
            graphs.pNext=&stat;
        }
        v13.pNext=&v12;v12.pNext=&m5;m5.pNext=&tensor;tensor.pNext=&graphs;
    }
    auto features=info<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    features.pNext=v13Available?&v13:nullptr;
    vkGetPhysicalDeviceFeatures2(physical,&features);
    if(graph) {
        check(v13.synchronization2 && m5.maintenance5 && tensor.tensors && graphs.dataGraph &&
              graphs.dataGraphShaderModule && v12.shaderFloat16,"Vulkan tensor features unavailable");
        stats=stat.dataGraphNeuralAcceleratorStatistics;
    } else if(!dense) check(v13.shaderIntegerDotProduct,"GPU 驱动不支持整数点积");

    // Request only the feature bits used in this execution path.
    auto enable13=info<VkPhysicalDeviceVulkan13Features>(v13.sType);
    auto enable12=info<VkPhysicalDeviceVulkan12Features>(v12.sType);
    auto enableTensor=info<VkPhysicalDeviceTensorFeaturesARM>(tensor.sType);
    auto enableGraph=info<VkPhysicalDeviceDataGraphFeaturesARM>(graphs.sType);
    if(graph) {
        enable13.synchronization2=true;enable13.pNext=&enable12;
        enable12.shaderFloat16=true;enable12.shaderInt8=v12.shaderInt8;enable12.pNext=&m5;
        m5.pNext=&enableTensor;
        enableTensor.tensors=true;enableTensor.shaderTensorAccess=tensor.shaderTensorAccess;
        enableTensor.pNext=&enableGraph;
        enableGraph.dataGraph=true;enableGraph.dataGraphShaderModule=true;
        if(stats) enableGraph.pNext=&stat;
    } else {
        integerDot=mode!=Compute::Basic && v13.shaderIntegerDotProduct;
        enable13.shaderIntegerDotProduct=integerDot;
        if(dense) {
            auto s=info<VkPhysicalDeviceSubgroupProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
            auto sizes=info<VkPhysicalDeviceSubgroupSizeControlProperties>(
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES);
            auto p=info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
            p.pNext=&s;
            if(v13Available) s.pNext=&sizes;
            vkGetPhysicalDeviceProperties2(physical,&p);
            subgroupSize=s.subgroupSize;
            constexpr uint32_t ops=VK_SUBGROUP_FEATURE_BASIC_BIT|VK_SUBGROUP_FEATURE_ARITHMETIC_BIT|
                                   VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
            subgroup16=mode==Compute::Dense && integerDot &&
                  v13.subgroupSizeControl && v13.computeFullSubgroups &&
                  (s.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT) && (s.supportedOperations&ops)==ops &&
                  (sizes.requiredSubgroupSizeStages&VK_SHADER_STAGE_COMPUTE_BIT) &&
                  sizes.minSubgroupSize<=16 && sizes.maxSubgroupSize>=16;
            enable13.subgroupSizeControl=subgroup16;
            enable13.computeFullSubgroups=subgroup16;
        }
    }
    float priority=1.0f;
    auto qe=info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qe.queueFamilyIndex=family;qe.queueCount=1;qe.pQueuePriorities=&priority;
    auto di=info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    di.pNext=graph || integerDot?&enable13:nullptr;
    di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qe;
    di.enabledExtensionCount=extensions.size();di.ppEnabledExtensionNames=extensions.data();
    result(vkCreateDevice(physical,&di,nullptr,&device),"vkCreateDevice");
    vkGetDeviceQueue(device,family,0,&queue);
    auto pi=info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    pi.queueFamilyIndex=family;
    result(vkCreateCommandPool(device,&pi,nullptr,&pool),"command pool");
    auto fi=info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    result(vkCreateFence(device,&fi,nullptr,&fence),"fence");
}

void Context::allocate(Storage &s,const VkMemoryRequirements &r,bool visible) {
    check(r.size>0 && r.size<=limit-allocated,"Vulkan memory budget exceeded");
    const auto flags=visible?(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT):VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    auto a=info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    a.allocationSize=r.size;
    for(uint32_t j=0;j<heaps.memoryTypeCount;j++) {
        if(!(r.memoryTypeBits&(1u<<j)) || (heaps.memoryTypes[j].propertyFlags&flags)!=uint32_t(flags)) continue;
        a.memoryTypeIndex=j;
        result(vkAllocateMemory(device,&a,nullptr,&s.memory),"Vulkan allocation");
        s.bytes=r.size;
        allocated+=r.size;
        if(visible) result(vkMapMemory(device,s.memory,0,r.size,0,&s.ptr),"map memory");
        return;
    }
    throw std::runtime_error("No compatible unified memory");
}

void Context::destroy(Storage &s) {
    if(!s.memory) return;
    if(s.ptr) vkUnmapMemory(device,s.memory);
    vkFreeMemory(device,s.memory,nullptr);
    allocated-=s.bytes;
    s={};
}

VkShaderModule Context::shader(const uint32_t *code,size_t bytes) {
    auto si=info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    si.codeSize=bytes;si.pCode=code;
    VkShaderModule module{};
    result(vkCreateShaderModule(device,&si,nullptr,&module),"shader module");
    return module;
}
VkCommandBuffer Context::begin() {
    auto a=info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    a.commandPool=pool;a.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;a.commandBufferCount=1;
    VkCommandBuffer cmd{};
    result(vkAllocateCommandBuffers(device,&a,&cmd),"allocate command buffer");
    auto b=info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    result(vkBeginCommandBuffer(cmd,&b),"begin command buffer");
    return cmd;
}
void Context::submit(VkCommandBuffer cmd) {
    result(vkResetFences(device,1,&fence),"reset fence");
    auto submit=info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
    result(vkQueueSubmit(queue,1,&submit,fence),"queue submit");
    result(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX),"queue completion");
}
Context::~Context() {
    if(device) {
        if(fence) vkDestroyFence(device,fence,nullptr);
        if(pool) vkDestroyCommandPool(device,pool,nullptr);
        vkDestroyDevice(device,nullptr);
    }
    if(instance) vkDestroyInstance(instance,nullptr);
}
} // namespace

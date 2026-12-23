#include "device.h"
#include <android/NeuralNetworks.h>
#include "third_party/vk_graph_compat.h"
#include <sys/auxv.h>
#include <asm/hwcap.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <sstream>
#include <vector>

namespace stella {
namespace {
std::string graphSets(VkInstance instance,VkPhysicalDevice gpu) {
    using Query = PFN_vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM;
    auto query=reinterpret_cast<Query>(vkGetInstanceProcAddr(instance,"vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM"));
    if(!query) return "unavailable";
    uint32_t n=0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,families.data());
    std::ostringstream desc;
    for(uint32_t family=0;family<n;family++) {
        if(!(families[family].queueFlags & VK_QUEUE_DATA_GRAPH_BIT_ARM)) continue;
        uint32_t count=0;
        if(query(gpu,family,&count,nullptr)!=VK_SUCCESS || !count || count>1024) continue;
        std::vector<VkQueueFamilyDataGraphPropertiesARM> values(count);
        for(auto &v:values) v.sType=VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_PROPERTIES_ARM;
        if(query(gpu,family,&count,values.data())!=VK_SUCCESS) continue;
        for(uint32_t i=0;i<count;i++) {
            auto &p=values[i];
            if(desc.tellp()>0) desc<<", ";
            auto &op=p.operation;
            desc<<"q"<<family<<" "<<std::string(op.name,strnlen(op.name,sizeof(op.name)))<<" v"<<op.version;
            if(p.engine.isForeign) desc<<" external";
            if(desc.tellp()>300) break;
        }
    }
    return desc.tellp()>0?desc.str():"unavailable";
}

// Restrict this diagnostic to a single explicitly selected accelerator. The
// CPU fallback of an unrestricted NNAPI request cannot verify device access.
struct NNProbe {
    ANeuralNetworksModel *model=nullptr;
    ANeuralNetworksCompilation *compiled=nullptr;
    ANeuralNetworksExecution *run=nullptr;
    ~NNProbe() {
        if(run) ANeuralNetworksExecution_free(run);
        if(compiled) ANeuralNetworksCompilation_free(compiled);
        if(model) ANeuralNetworksModel_free(model);
    }
    std::string test(const ANeuralNetworksDevice *device) {
        constexpr int W=16;
        uint32_t dims[2]={1,W}, wdims[2]={W,W};
        ANeuralNetworksOperandType io{ANEURALNETWORKS_TENSOR_FLOAT32,2,dims,0,0};
        ANeuralNetworksOperandType weights{ANEURALNETWORKS_TENSOR_FLOAT32,2,wdims,0,0};
        ANeuralNetworksOperandType bias{ANEURALNETWORKS_TENSOR_FLOAT32,1,dims+1,0,0};
        ANeuralNetworksOperandType act{ANEURALNETWORKS_INT32,0,nullptr,0,0};
        float x[W],w[W*W]={},b[W]={},y[W]={};
        for(int i=0;i<W;i++){ x[i]=float(i-7); w[i*W+i]=2; b[i]=1; }
        int32_t no=ANEURALNETWORKS_FUSED_NONE;
        uint32_t ins[]={0,1,2,3},outs[]={4};
        if(ANeuralNetworksModel_create(&model)) return "create failed";
        for(auto *a:{&io,&weights,&bias,&act,&io}) {
            if(ANeuralNetworksModel_addOperand(model,a)) return "type rejected";
        }
        if(ANeuralNetworksModel_setOperandValue(model,1,w,sizeof(w)) ||
           ANeuralNetworksModel_setOperandValue(model,2,b,sizeof(b)) ||
           ANeuralNetworksModel_setOperandValue(model,3,&no,sizeof(no)) ||
           ANeuralNetworksModel_addOperation(model,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs) ||
           ANeuralNetworksModel_identifyInputsAndOutputs(model,1,ins,1,outs) ||
           ANeuralNetworksModel_finish(model)) return "model rejected";
        bool supported=false;
        if(ANeuralNetworksModel_getSupportedOperationsForDevices(model,&device,1,&supported) || !supported)
            return "FP32 FC unsupported";
        if(ANeuralNetworksCompilation_createForDevices(model,&device,1,&compiled) ||
           ANeuralNetworksCompilation_finish(compiled) ||
           ANeuralNetworksExecution_create(compiled,&run)) return "compile failed";
        bool timing=!ANeuralNetworksExecution_setMeasureTiming(run,true);
        if(ANeuralNetworksExecution_setInput(run,0,nullptr,x,sizeof(x)) ||
           ANeuralNetworksExecution_setOutput(run,0,nullptr,y,sizeof(y)) ||
           ANeuralNetworksExecution_compute(run)) return "execute failed";
        for(int i=0;i<W;i++) if(!(std::abs(y[i]-(x[i]*2+1))<1e-4f)) return "wrong result";
        uint64_t ns=UINT64_MAX;
        if(timing && !ANeuralNetworksExecution_getDuration(run,ANEURALNETWORKS_DURATION_ON_HARDWARE,&ns)
            && ns!=UINT64_MAX) return "FC OK "+std::to_string(ns)+" ns";
        return "FC OK, hardware time unknown";
    }
};
}
std::string devices() {
    std::ostringstream out;
    out<<"CPU: Arm64";
#ifdef __aarch64__
    if(getauxval(AT_HWCAP)&HWCAP_ASIMDDP) out<<" · DotProd";
    if(getauxval(AT_HWCAP2)&HWCAP2_I8MM) out<<" · I8MM";
    if(getauxval(AT_HWCAP2)&HWCAP2_SME2) out<<" · SME2";
#endif
    out<<"\nGPU: ";
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO,nullptr,"StellaLink",1,nullptr,0,VK_API_VERSION_1_1};
    VkInstanceCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo=&app;
    VkInstance inst=VK_NULL_HANDLE;
    bool found=false;
    if(vkCreateInstance(&ci,nullptr,&inst)==VK_SUCCESS) {
        uint32_t n=0;
        vkEnumeratePhysicalDevices(inst,&n,nullptr);
        std::vector<VkPhysicalDevice> devices(n);
        if(n && vkEnumeratePhysicalDevices(inst,&n,devices.data())==VK_SUCCESS) {
            for(auto gpu:devices) {
                VkPhysicalDeviceProperties info{};
                vkGetPhysicalDeviceProperties(gpu,&info);
                out<<info.deviceName<<" · Vulkan "<<VK_VERSION_MAJOR(info.apiVersion)<<"."<<VK_VERSION_MINOR(info.apiVersion);
                uint32_t extN=0;
                vkEnumerateDeviceExtensionProperties(gpu,nullptr,&extN,nullptr);
                std::vector<VkExtensionProperties> exts(extN);
                vkEnumerateDeviceExtensionProperties(gpu,nullptr,&extN,exts.data());
                auto has=[&](std::string s){return std::any_of(exts.begin(),exts.end(),[&](auto &e){return s==e.extensionName;});};
                out<<"\nNX: ARM tensors="<<has("VK_ARM_tensors")<<", data graph="<<has("VK_ARM_data_graph");
                if(has("VK_ARM_data_graph")) out<<"\nGraph: "<<graphSets(inst,gpu);
                if(info.apiVersion>=VK_API_VERSION_1_1) {
                    VkPhysicalDeviceSubgroupProperties group{};
                    group.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
                    VkPhysicalDeviceProperties2 p{};
                    p.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;p.pNext=&group;
                    vkGetPhysicalDeviceProperties2(gpu,&p);
                    out<<"\nCompute: dense=1 subgroup="<<group.subgroupSize;
                    if(info.apiVersion>=VK_API_VERSION_1_3) {
                        VkPhysicalDeviceVulkan13Features v13{};
                        v13.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                        VkPhysicalDeviceFeatures2 features{};
                        features.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                        features.pNext=&v13;
                        vkGetPhysicalDeviceFeatures2(gpu,&features);
                        out<<" intDot="<<v13.shaderIntegerDotProduct;
                    }
                }
                out<<"\nVkCaps: storageMiB="<<(info.limits.maxStorageBufferRange>>20)
                   <<" tosa="<<has("VK_ARM_data_graph_instruction_set_tosa")
                   <<" stats="<<has("VK_ARM_data_graph_neural_accelerator_statistics");
                if(info.apiVersion>=VK_API_VERSION_1_3 || has("VK_KHR_shader_integer_dot_product")) {
                    VkPhysicalDeviceShaderIntegerDotProductProperties dot{};
                    dot.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
                    VkPhysicalDeviceProperties2 more{};
                    more.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                    more.pNext=&dot;vkGetPhysicalDeviceProperties2(gpu,&more);
                    out<<" dot4="<<dot.integerDotProduct4x8BitPackedSignedAccelerated;
                }
                found=true;
            }
        }
        vkDestroyInstance(inst,nullptr);
    }
    if(!found) out<<"Vulkan unavailable";
    uint32_t nd=0;
    out<<"\nNNAPI: ";
    if(ANeuralNetworks_getDeviceCount(&nd)!=0 || nd==0) {out<<"no drivers";return out.str();}
    for(uint32_t i=0;i<nd;i++){
        ANeuralNetworksDevice *d=nullptr;
        const char *name=nullptr; int32_t kind=0;
        if(ANeuralNetworks_getDevice(i,&d) || ANeuralNetworksDevice_getName(d,&name) ||
           ANeuralNetworksDevice_getType(d,&kind)) continue;
        if(i) out<<", ";
        out<<name;
        if(kind==ANEURALNETWORKS_DEVICE_ACCELERATOR) out<<" ("<<NNProbe{}.test(d)<<")";
        else if(kind==ANEURALNETWORKS_DEVICE_CPU) out<<" (CPU)";
        else if(kind==ANEURALNETWORKS_DEVICE_GPU) out<<" (GPU)";
    }
    return out.str();
}
} // namespace

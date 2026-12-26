#pragma once
#include "third_party/vk_graph_compat.h"
#include "gguf.h"
#include <array>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#ifdef _WIN32
#include "windows_vulkan.h"
#endif

namespace stella::vk {
inline void result(VkResult status, const char *action) {
    if(status!=VK_SUCCESS) throw std::runtime_error(std::string(action)+" (VkResult "+std::to_string(status)+")");
}
template<class T> T info(VkStructureType type) {
    T data{};
    data.sType=type;
    return data;
}

enum class Compute { Standard, Dense, Shared, Basic };
struct Context {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t family{};
    VkPhysicalDeviceProperties caps{};
    VkPhysicalDeviceMemoryProperties heaps{};
    VkCommandPool pool{};
    VkFence fence{};
    uint64_t allocated=0,limit=0;
    bool stats=false,subgroup16=false,integerDot=false;
    uint32_t subgroupSize=0;
    struct Storage {
        VkDeviceMemory memory{};
        VkDeviceSize bytes{};
        void *ptr=nullptr;
    };
    void open(bool graph,uint64_t maxBytes,bool wantStats=false,Compute mode=Compute::Standard);
    void allocate(Storage &storage,const VkMemoryRequirements &requirements,bool visible);
    void destroy(Storage &storage);
    VkShaderModule shader(const uint32_t *code,size_t bytes);
    VkCommandBuffer begin();
    void submit(VkCommandBuffer command);
    Context()=default;
    Context(const Context&)=delete;
    ~Context();
    template<typename T> T get(const char *entry) {
        auto fn=reinterpret_cast<T>(vkGetDeviceProcAddr(device,entry));
        if(!fn) throw std::runtime_error(std::string("Vulkan function missing: ")+entry);
        return fn;
    }
};
} // namespace

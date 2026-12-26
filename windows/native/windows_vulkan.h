#pragma once
// Resolve the system loader lazily. Missing Vulkan must never prevent
// the desktop library from loading for CPU-only generation.
#include <windows.h>
#include <stdexcept>
namespace stella::vk {
#define STELLA_VULKAN_ENTRIES(F) \
    F(vkAllocateCommandBuffers) \
    F(vkAllocateDescriptorSets) \
    F(vkAllocateMemory) \
    F(vkBeginCommandBuffer) \
    F(vkBindBufferMemory) \
    F(vkCmdBindDescriptorSets) \
    F(vkCmdBindPipeline) \
    F(vkCmdCopyBuffer) \
    F(vkCmdDispatch) \
    F(vkCmdFillBuffer) \
    F(vkCmdPipelineBarrier) \
    F(vkCmdPushConstants) \
    F(vkCreateBuffer) \
    F(vkCreateCommandPool) \
    F(vkCreateComputePipelines) \
    F(vkCreateDescriptorPool) \
    F(vkCreateDescriptorSetLayout) \
    F(vkCreateDevice) \
    F(vkCreateFence) \
    F(vkCreateInstance) \
    F(vkCreatePipelineLayout) \
    F(vkCreateShaderModule) \
    F(vkDestroyBuffer) \
    F(vkDestroyCommandPool) \
    F(vkDestroyDescriptorPool) \
    F(vkDestroyDescriptorSetLayout) \
    F(vkDestroyDevice) \
    F(vkDestroyFence) \
    F(vkDestroyInstance) \
    F(vkDestroyPipeline) \
    F(vkDestroyPipelineLayout) \
    F(vkDestroyShaderModule) \
    F(vkDeviceWaitIdle) \
    F(vkEndCommandBuffer) \
    F(vkEnumerateDeviceExtensionProperties) \
    F(vkEnumeratePhysicalDevices) \
    F(vkFreeCommandBuffers) \
    F(vkFreeMemory) \
    F(vkGetBufferMemoryRequirements) \
    F(vkGetDeviceProcAddr) \
    F(vkGetDeviceQueue) \
    F(vkGetInstanceProcAddr) \
    F(vkGetPhysicalDeviceFeatures2) \
    F(vkGetPhysicalDeviceMemoryProperties) \
    F(vkGetPhysicalDeviceProperties) \
    F(vkGetPhysicalDeviceProperties2) \
    F(vkGetPhysicalDeviceQueueFamilyProperties) \
    F(vkMapMemory) \
    F(vkQueueSubmit) \
    F(vkResetFences) \
    F(vkUnmapMemory) \
    F(vkUpdateDescriptorSets) \
    F(vkWaitForFences) \
    F(vkGetPhysicalDeviceMemoryProperties2)
#define STELLA_DECLARE(name) inline PFN_##name name{};
STELLA_VULKAN_ENTRIES(STELLA_DECLARE)
#undef STELLA_DECLARE
inline void loadSystemVulkan() {
    static const bool loaded=[] {
        HMODULE loader=LoadLibraryExW(L"vulkan-1.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!loader) throw std::runtime_error("未检测到 Vulkan 驱动");
#define STELLA_LOAD(name) name=reinterpret_cast<PFN_##name>(GetProcAddress(loader,#name)); \
        if(!name) {FreeLibrary(loader);throw std::runtime_error("Vulkan 缺少 " #name);}
        STELLA_VULKAN_ENTRIES(STELLA_LOAD)
#undef STELLA_LOAD
        return true;
    }();
    (void)loaded;
}
#undef STELLA_VULKAN_ENTRIES
} // namespace stella::vk

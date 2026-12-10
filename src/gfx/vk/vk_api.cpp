#include "gfx/vk/vk_api.h"

#define ARMSVR_VK_DEFINE(name) PFN_##name name = nullptr;
PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
ARMSVR_VK_GLOBAL(ARMSVR_VK_DEFINE)
ARMSVR_VK_INSTANCE(ARMSVR_VK_DEFINE)
ARMSVR_VK_DEVICE(ARMSVR_VK_DEFINE)
#undef ARMSVR_VK_DEFINE

namespace armsvr::vk {

bool load_global() {
    static HMODULE dll = LoadLibraryA("vulkan-1.dll");
    if (!dll) return false;
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        reinterpret_cast<void*>(GetProcAddress(dll, "vkGetInstanceProcAddr")));
    if (!vkGetInstanceProcAddr) return false;
#define ARMSVR_VK_LOAD(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(nullptr, #name));
    ARMSVR_VK_GLOBAL(ARMSVR_VK_LOAD)
#undef ARMSVR_VK_LOAD
    return vkCreateInstance != nullptr;
}

void load_instance(VkInstance i) {
#define ARMSVR_VK_LOAD(name) name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(i, #name));
    ARMSVR_VK_INSTANCE(ARMSVR_VK_LOAD)
#undef ARMSVR_VK_LOAD
}

void load_device(VkDevice d) {
#define ARMSVR_VK_LOAD(name) name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(d, #name));
    ARMSVR_VK_DEVICE(ARMSVR_VK_LOAD)
#undef ARMSVR_VK_LOAD
}

}  // namespace armsvr::vk

#pragma once
// One Vulkan instance + device + graphics queue for the whole process.
// The device is created with what the NVN shim relies on: Vulkan 1.3 (dynamic rendering,
// synchronization2), buffer device address (NVN GPU virtual addresses), timeline semaphores (NVNsync),
// swapchain, and VK_EXT_external_memory_host when available (NVN memory pools import the guest's own
// pages, so the CPU writes of the game are seen by the GPU without copies).
// When OpenXR drives the session, create() is the one place to replace with the XR_KHR_vulkan_enable2
// path (xrCreateVulkanInstanceKHR / xrCreateVulkanDeviceKHR); everything else uses these fields.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "gfx/vk/vk_api.h"

namespace armsvr::vk {

struct ExternalVulkanHooks {
    std::function<std::vector<std::string>()> extra_instance_extensions;
    std::function<std::vector<std::string>()> extra_device_extensions;
    std::function<bool(const VkInstanceCreateInfo* create_info, VkInstance* out_instance, std::string& error)>
        create_instance;
    std::function<bool(VkInstance instance, VkPhysicalDevice* out_physical, std::string& error)>
        get_physical_device;
    std::function<bool(VkPhysicalDevice physical, const VkDeviceCreateInfo* create_info, VkDevice* out_device,
                       std::string& error)>
        create_device;
};

void set_external_vulkan_hooks(const ExternalVulkanHooks* hooks);

struct PipelineCacheIdentity {
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint32_t driver_version = 0;
    std::uint8_t pipeline_cache_uuid[16] = {};
};

// Wraps raw VkPipelineCache data with a GPU/driver identity header and FNV-1a checksum.
std::vector<std::uint8_t> pack_pipeline_cache_blob(const PipelineCacheIdentity& id,
                                                   const std::uint8_t* payload, std::size_t payload_size);
bool unpack_pipeline_cache_blob(const std::uint8_t* blob, std::size_t blob_size,
                                const PipelineCacheIdentity& expected_id,
                                const std::uint8_t*& out_payload, std::size_t& out_payload_size);

struct Context {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    bool host_import = false;                 // VK_EXT_external_memory_host enabled
    VkDeviceSize host_import_alignment = 0;   // minImportedHostPointerAlignment
    bool mirror_clamp_to_edge = false;        // VkPhysicalDeviceVulkan12Features::samplerMirrorClampToEdge
    bool sampler_anisotropy = false;          // VkPhysicalDeviceFeatures::samplerAnisotropy
    bool depth_bias_clamp = false;            // VkPhysicalDeviceFeatures::depthBiasClamp
    bool custom_border_color = false;         // VK_EXT_custom_border_color enabled
    VkCommandPool pool = VK_NULL_HANDLE;      // for short one-off command buffers (uploads, blits)
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;  // persistent driver shader/pipeline cache
    std::string pipeline_cache_path;
    std::size_t pipeline_cache_loaded_bytes = 0;

    bool create(std::string& error);
    void destroy();
    bool save_pipeline_cache();
    bool save_pipeline_cache_async();
    // Index of a memory type allowed by `type_bits` with all `flags`; UINT32_MAX if there is none.
    std::uint32_t memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags flags) const;
    // Records with `record`, submits and waits (for setup work such as layout transitions).
    template <class F> bool one_shot(F record);

private:
    VkCommandBuffer begin_one_shot();
    bool end_one_shot(VkCommandBuffer cb);
};

template <class F> bool Context::one_shot(F record) {
    VkCommandBuffer cb = begin_one_shot();
    if (!cb) return false;
    record(cb);
    return end_one_shot(cb);
}

Context& context();      // the process-wide context (created lazily by nvnDeviceInitialize)
std::mutex& queue_mutex();  // serializes Vulkan queue submits, presents, and queue/device waits

}  // namespace armsvr::vk

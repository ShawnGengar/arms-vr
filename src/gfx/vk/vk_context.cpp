#include "gfx/vk/vk_context.h"
#include "runtime/host_settings.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace armsvr::vk {
namespace {

constexpr char kCacheMagic[8] = {'A', 'R', 'M', 'S', 'V', 'K', 'P', 'C'};
constexpr std::uint32_t kCacheFormatVersion = 1;
constexpr std::size_t kCacheHeaderSize = 56;  // 8 magic + 4 ver + 4 vendor + 4 dev + 4 drv + 16 uuid + 8 len + 8 hash

std::uint64_t fnv1a_64(const std::uint8_t* data, std::size_t len) {
    std::uint64_t h = 14695981039346656037ull;
    for (std::size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

PipelineCacheIdentity identity_from_props(const VkPhysicalDeviceProperties& p) {
    PipelineCacheIdentity id{};
    id.vendor_id = p.vendorID;
    id.device_id = p.deviceID;
    id.driver_version = p.driverVersion;
    static_assert(sizeof(id.pipeline_cache_uuid) == sizeof(p.pipelineCacheUUID));
    std::memcpy(id.pipeline_cache_uuid, p.pipelineCacheUUID, sizeof(id.pipeline_cache_uuid));
    return id;
}

std::string resolve_pipeline_cache_path() {
    if (const char* env = std::getenv("ARMSVR_PIPELINE_CACHE")) {
        if (!env[0] || std::strcmp(env, "0") == 0 || std::strcmp(env, "none") == 0) return {};
        return env;
    }
    if (const std::filesystem::path data = host_data_dir(); !data.empty()) {
        return (data / "cache" / "vk_pipeline.bin").string();
    }
    return "cache/vk_pipeline.bin";
}

std::mutex g_cache_save_mu;
bool g_cache_destroyed = false;
std::size_t g_last_saved_payload_size = 0;
std::uint64_t g_last_saved_payload_hash = 0;
std::atomic<bool> g_async_save_busy{false};
const ExternalVulkanHooks* g_external_vulkan_hooks = nullptr;

void append_unique_ext(std::vector<const char*>& dst, std::vector<std::string>& storage, const std::string& ext) {
    if (ext.empty()) return;
    for (const char* cur : dst) {
        if (ext == cur) return;
    }
    storage.push_back(ext);
    dst.push_back(storage.back().c_str());
}

bool read_pipeline_cache_bytes(VkDevice device, VkPipelineCache pipeline_cache, std::vector<std::uint8_t>& out) {
    if (!device || !pipeline_cache || !vkGetPipelineCacheData) return false;
    std::size_t size = 0;
    if (vkGetPipelineCacheData(device, pipeline_cache, &size, nullptr) != VK_SUCCESS || size == 0) return false;
    out.resize(size);
    if (vkGetPipelineCacheData(device, pipeline_cache, &size, out.data()) != VK_SUCCESS || size == 0) return false;
    out.resize(size);
    return true;
}

bool write_pipeline_cache_file_locked(const std::string& path, const PipelineCacheIdentity& id,
                                      const std::vector<std::uint8_t>& data) {
    if (path.empty() || data.empty()) return false;
    const std::size_t size = data.size();
    const std::uint64_t hash = fnv1a_64(data.data(), size);
    if (size == g_last_saved_payload_size && hash == g_last_saved_payload_hash) return true;

    std::vector<std::uint8_t> blob(kCacheHeaderSize + size);
    std::memcpy(blob.data() + 0, kCacheMagic, 8);
    std::memcpy(blob.data() + 8, &kCacheFormatVersion, 4);
    std::memcpy(blob.data() + 12, &id.vendor_id, 4);
    std::memcpy(blob.data() + 16, &id.device_id, 4);
    std::memcpy(blob.data() + 20, &id.driver_version, 4);
    std::memcpy(blob.data() + 24, id.pipeline_cache_uuid, 16);
    const std::uint64_t plen = size;
    std::memcpy(blob.data() + 40, &plen, 8);
    std::memcpy(blob.data() + 48, &hash, 8);
    std::memcpy(blob.data() + kCacheHeaderSize, data.data(), size);

    const std::filesystem::path dst(path);
    std::error_code ec;
    if (dst.has_parent_path()) std::filesystem::create_directories(dst.parent_path(), ec);
    const std::filesystem::path tmp = dst.parent_path() / (dst.filename().string() + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        out.flush();
        if (!out.good()) return false;
    }
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::filesystem::remove(dst, ec);
        ec.clear();
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    g_last_saved_payload_size = size;
    g_last_saved_payload_hash = hash;
    std::fprintf(stderr, "[arms-vr] Vulkan pipeline cache saved: %zu bytes (%s)\n", size, path.c_str());
    return true;
}

bool has_extension(const std::vector<VkExtensionProperties>& list, const char* name) {
    for (const auto& e : list)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

// Validation layer output (ARMSVR_VK_VALIDATION=1) goes to the project log: warnings and errors only, each message once.
VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    static std::unordered_set<std::string> seen;
    static std::mutex lock;
    std::lock_guard<std::mutex> g(lock);
    const std::string key = std::string(data->pMessageIdName ? data->pMessageIdName : "") + std::to_string(data->messageIdNumber);
    if (!seen.insert(key).second) return VK_FALSE;
    std::fprintf(stderr, "[arms-vr] vulkan %s: %s\n", severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "ERROR" : "warning",
                 data->pMessage);
    return VK_FALSE;
}

}  // namespace

std::vector<std::uint8_t> pack_pipeline_cache_blob(const PipelineCacheIdentity& id,
                                                   const std::uint8_t* payload, std::size_t payload_size) {
    std::vector<std::uint8_t> out(kCacheHeaderSize + payload_size);
    std::memcpy(out.data() + 0, kCacheMagic, 8);
    std::memcpy(out.data() + 8, &kCacheFormatVersion, 4);
    std::memcpy(out.data() + 12, &id.vendor_id, 4);
    std::memcpy(out.data() + 16, &id.device_id, 4);
    std::memcpy(out.data() + 20, &id.driver_version, 4);
    std::memcpy(out.data() + 24, id.pipeline_cache_uuid, 16);
    const std::uint64_t plen = payload_size;
    const std::uint64_t phash = (payload && payload_size > 0) ? fnv1a_64(payload, payload_size) : 0ull;
    std::memcpy(out.data() + 40, &plen, 8);
    std::memcpy(out.data() + 48, &phash, 8);
    if (payload && payload_size > 0) std::memcpy(out.data() + kCacheHeaderSize, payload, payload_size);
    return out;
}

bool unpack_pipeline_cache_blob(const std::uint8_t* blob, std::size_t blob_size,
                                const PipelineCacheIdentity& expected_id,
                                const std::uint8_t*& out_payload, std::size_t& out_payload_size) {
    out_payload = nullptr;
    out_payload_size = 0;
    if (!blob || blob_size < kCacheHeaderSize) return false;
    if (std::memcmp(blob, kCacheMagic, 8) != 0) return false;
    std::uint32_t ver = 0, vendor = 0, dev = 0, drv = 0;
    std::uint64_t plen = 0, phash = 0;
    std::memcpy(&ver, blob + 8, 4);
    std::memcpy(&vendor, blob + 12, 4);
    std::memcpy(&dev, blob + 16, 4);
    std::memcpy(&drv, blob + 20, 4);
    std::memcpy(&plen, blob + 40, 8);
    std::memcpy(&phash, blob + 48, 8);
    if (ver != kCacheFormatVersion) return false;
    if (vendor != expected_id.vendor_id || dev != expected_id.device_id || drv != expected_id.driver_version) return false;
    if (std::memcmp(blob + 24, expected_id.pipeline_cache_uuid, 16) != 0) return false;
    if (plen == 0 || kCacheHeaderSize + plen != blob_size) return false;
    const std::uint8_t* payload = blob + kCacheHeaderSize;
    if (fnv1a_64(payload, static_cast<std::size_t>(plen)) != phash) return false;
    out_payload = payload;
    out_payload_size = static_cast<std::size_t>(plen);
    return true;
}

Context& context() {
    static Context ctx;
    return ctx;
}

void set_external_vulkan_hooks(const ExternalVulkanHooks* hooks) { g_external_vulkan_hooks = hooks; }

bool Context::create(std::string& error) {
    if (device) return true;
    if (!load_global()) return error = "vulkan-1.dll not found (install a GPU driver with Vulkan support)", false;
    std::uint32_t api = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&api);
    if (api < VK_API_VERSION_1_3) return error = "the Vulkan loader is older than 1.3", false;

    std::vector<const char*> inst_ext = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
    std::vector<std::string> inst_ext_storage;
    if (g_external_vulkan_hooks && g_external_vulkan_hooks->extra_instance_extensions) {
        for (const std::string& e : g_external_vulkan_hooks->extra_instance_extensions())
            append_unique_ext(inst_ext, inst_ext_storage, e);
    }
    std::vector<const char*> layers;
    if (const char* v = std::getenv("ARMSVR_VK_VALIDATION"); v && *v == '1') {  // needs the validation layer installed
        std::uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> avail(n);
        vkEnumerateInstanceLayerProperties(&n, avail.data());
        for (const auto& l : avail)
            if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) layers.push_back("VK_LAYER_KHRONOS_validation");
        if (layers.empty()) std::fprintf(stderr, "[arms-vr] ARMSVR_VK_VALIDATION=1 but VK_LAYER_KHRONOS_validation is not installed\n");
        else append_unique_ext(inst_ext, inst_ext_storage, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "arms-vr";
    app.pEngineName = "arms-vr";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = static_cast<std::uint32_t>(inst_ext.size());
    ici.ppEnabledExtensionNames = inst_ext.data();
    ici.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
    ici.ppEnabledLayerNames = layers.data();
    if (g_external_vulkan_hooks && g_external_vulkan_hooks->create_instance) {
        if (!g_external_vulkan_hooks->create_instance(&ici, &instance, error)) return false;
    } else {
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return error = "vkCreateInstance failed", false;
    }
    load_instance(instance);
    if (!layers.empty() && vkCreateDebugUtilsMessengerEXT) {
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        mi.pfnUserCallback = debug_callback;
        VkDebugUtilsMessengerEXT messenger;
        vkCreateDebugUtilsMessengerEXT(instance, &mi, nullptr, &messenger);
        std::fprintf(stderr, "[arms-vr] Vulkan validation layer on\n");
    }

    // Physical device: honor external OpenXR runtime GPU requirement if provided, otherwise pick best Vulkan 1.3 GPU.
    if (g_external_vulkan_hooks && g_external_vulkan_hooks->get_physical_device) {
        VkPhysicalDevice xr_gpu = VK_NULL_HANDLE;
        if (!g_external_vulkan_hooks->get_physical_device(instance, &xr_gpu, error)) return false;
        if (xr_gpu != VK_NULL_HANDLE) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(xr_gpu, &p);
            if (p.apiVersion < VK_API_VERSION_1_3)
                return error = "OpenXR GPU driver is older than Vulkan 1.3", false;
            std::uint32_t nq = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(xr_gpu, &nq, nullptr);
            std::vector<VkQueueFamilyProperties> qf(nq);
            vkGetPhysicalDeviceQueueFamilyProperties(xr_gpu, &nq, qf.data());
            for (std::uint32_t q = 0; q < nq; ++q) {
                if (qf[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
                    physical = xr_gpu;
                    queue_family = q;
                    props = p;
                    break;
                }
            }
        }
    }
    if (!physical) {
        std::uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> gpus(count);
        vkEnumeratePhysicalDevices(instance, &count, gpus.data());
        int best_score = -1;
        for (VkPhysicalDevice gpu : gpus) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(gpu, &p);
            if (p.apiVersion < VK_API_VERSION_1_3) continue;
            std::uint32_t nq = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &nq, nullptr);
            std::vector<VkQueueFamilyProperties> qf(nq);
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &nq, qf.data());
            for (std::uint32_t q = 0; q < nq; ++q) {
                if (!(qf[q].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
                const int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1;
                if (score > best_score) best_score = score, physical = gpu, queue_family = q, props = p;
                break;
            }
        }
    }
    if (!physical) return error = "no Vulkan 1.3 GPU with a graphics queue", false;

    std::uint32_t next = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &next, nullptr);
    std::vector<VkExtensionProperties> dev_ext(next);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &next, dev_ext.data());
    if (!has_extension(dev_ext, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) return error = "GPU without VK_KHR_swapchain", false;
    std::vector<const char*> enable = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    host_import = has_extension(dev_ext, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (host_import) {
        enable.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &hp;
        vkGetPhysicalDeviceProperties2(physical, &p2);
        host_import_alignment = hp.minImportedHostPointerAlignment;
    }

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCustomBorderColorFeaturesEXT cb_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    f12.pNext = &f13;
    if (has_extension(dev_ext, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME)) f13.pNext = &cb_feat;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(physical, &f2);
    if (!f12.bufferDeviceAddress || !f12.timelineSemaphore || !f13.dynamicRendering || !f13.synchronization2)
        return error = "GPU lacks bufferDeviceAddress / timelineSemaphore / dynamicRendering / synchronization2", false;
    VkPhysicalDeviceVulkan12Features want12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features want13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCustomBorderColorFeaturesEXT want_cb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    want12.pNext = &want13;
    want12.bufferDeviceAddress = VK_TRUE;
    want12.timelineSemaphore = VK_TRUE;
    mirror_clamp_to_edge = f12.samplerMirrorClampToEdge != VK_FALSE;
    want12.samplerMirrorClampToEdge = mirror_clamp_to_edge ? VK_TRUE : VK_FALSE;
    want13.dynamicRendering = VK_TRUE;
    want13.synchronization2 = VK_TRUE;
    if (cb_feat.customBorderColors && cb_feat.customBorderColorWithoutFormat) {
        enable.push_back(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
        custom_border_color = true;
        want_cb.customBorderColors = VK_TRUE;
        want_cb.customBorderColorWithoutFormat = VK_TRUE;
        want13.pNext = &want_cb;
    }
    std::vector<std::string> dev_ext_storage;
    if (g_external_vulkan_hooks && g_external_vulkan_hooks->extra_device_extensions) {
        for (const std::string& e : g_external_vulkan_hooks->extra_device_extensions())
            if (has_extension(dev_ext, e.c_str())) append_unique_ext(enable, dev_ext_storage, e);
    }
    VkPhysicalDeviceFeatures2 want2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    want2.pNext = &want12;
    want2.features.robustBufferAccess = f2.features.robustBufferAccess;
    want2.features.imageCubeArray = f2.features.imageCubeArray;
    want2.features.largePoints = f2.features.largePoints;
    want2.features.independentBlend = f2.features.independentBlend;
    sampler_anisotropy = f2.features.samplerAnisotropy != VK_FALSE;
    want2.features.samplerAnisotropy = sampler_anisotropy ? VK_TRUE : VK_FALSE;
    depth_bias_clamp = f2.features.depthBiasClamp != VK_FALSE;
    want2.features.depthBiasClamp = depth_bias_clamp ? VK_TRUE : VK_FALSE;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &want2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<std::uint32_t>(enable.size());
    dci.ppEnabledExtensionNames = enable.data();
    if (g_external_vulkan_hooks && g_external_vulkan_hooks->create_device) {
        if (!g_external_vulkan_hooks->create_device(physical, &dci, &device, error)) return false;
    } else {
        if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) return error = "vkCreateDevice failed", false;
    }
    load_device(device);
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = queue_family;
    if (vkCreateCommandPool(device, &pci, nullptr, &pool) != VK_SUCCESS) return error = "vkCreateCommandPool failed", false;

    pipeline_cache_path = resolve_pipeline_cache_path();
    pipeline_cache_loaded_bytes = 0;
    if (vkCreatePipelineCache) {
        std::vector<std::uint8_t> file_bytes;
        const std::uint8_t* init_payload = nullptr;
        std::size_t init_size = 0;
        bool had_file = false;
        if (!pipeline_cache_path.empty()) {
            std::ifstream in(pipeline_cache_path, std::ios::binary | std::ios::ate);
            if (in) {
                had_file = true;
                const std::streamoff sz = in.tellg();
                if (sz > 0 && sz <= (256LL << 20)) {
                    file_bytes.resize(static_cast<std::size_t>(sz));
                    in.seekg(0, std::ios::beg);
                    if (in.read(reinterpret_cast<char*>(file_bytes.data()), sz)) {
                        unpack_pipeline_cache_blob(file_bytes.data(), file_bytes.size(), identity_from_props(props),
                                                   init_payload, init_size);
                    }
                }
            }
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        pcci.initialDataSize = init_size;
        pcci.pInitialData = init_payload;
        if (vkCreatePipelineCache(device, &pcci, nullptr, &pipeline_cache) != VK_SUCCESS) {
            pcci.initialDataSize = 0;
            pcci.pInitialData = nullptr;
            init_size = 0;
            vkCreatePipelineCache(device, &pcci, nullptr, &pipeline_cache);
        }
        pipeline_cache_loaded_bytes = init_size;
        {
            std::lock_guard<std::mutex> lk(g_cache_save_mu);
            g_cache_destroyed = false;
        }
        if (init_size > 0) {
            std::lock_guard<std::mutex> lk(g_cache_save_mu);
            g_last_saved_payload_size = init_size;
            g_last_saved_payload_hash = fnv1a_64(init_payload, init_size);
            std::fprintf(stderr, "[arms-vr] Vulkan pipeline cache loaded: %zu bytes (%s)\n", init_size,
                         pipeline_cache_path.c_str());
        } else if (!pipeline_cache_path.empty()) {
            std::fprintf(stderr, "[arms-vr] Vulkan pipeline cache: %s (%s)\n",
                         had_file ? "rebuilding after GPU/driver change or invalid file" : "new",
                         pipeline_cache_path.c_str());
        }
    }

    std::fprintf(stderr, "[arms-vr] Vulkan: %s (API %u.%u), host-memory import %s\n", props.deviceName,
                 VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion), host_import ? "yes" : "no");
    return true;
}

bool Context::save_pipeline_cache() {
    if (!device || !pipeline_cache || !vkGetPipelineCacheData || pipeline_cache_path.empty()) return false;
    std::lock_guard<std::mutex> lk(g_cache_save_mu);
    if (g_cache_destroyed) return false;
    std::vector<std::uint8_t> data;
    if (!read_pipeline_cache_bytes(device, pipeline_cache, data)) return false;
    return write_pipeline_cache_file_locked(pipeline_cache_path, identity_from_props(props), data);
}

bool Context::save_pipeline_cache_async() {
    if (!device || !pipeline_cache || !vkGetPipelineCacheData || pipeline_cache_path.empty()) return false;
    if (g_async_save_busy.exchange(true, std::memory_order_acq_rel)) return false;
    const VkDevice dev = device;
    const VkPipelineCache pc = pipeline_cache;
    const std::string path = pipeline_cache_path;
    const PipelineCacheIdentity id = identity_from_props(props);
    static const bool prof = [] {
        const char* v = std::getenv("ARMSVR_NVN_PROFILE");
        return v && *v == '1';
    }();
    std::thread([dev, pc, path, id]() {
        struct ResetBusy {
            ~ResetBusy() { g_async_save_busy.store(false, std::memory_order_release); }
        } reset_busy;
        std::lock_guard<std::mutex> lk(g_cache_save_mu);
        if (g_cache_destroyed) return;
        using Clock = std::chrono::steady_clock;
        const auto t0 = prof ? Clock::now() : Clock::time_point{};
        std::vector<std::uint8_t> data;
        if (!read_pipeline_cache_bytes(dev, pc, data)) return;
        const auto t1 = prof ? Clock::now() : Clock::time_point{};
        write_pipeline_cache_file_locked(path, id, data);
        if (prof) {
            const auto t2 = Clock::now();
            const double read_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double write_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            std::fprintf(stderr, "[arms-vr] pipeline cache async save: read=%.2fms write=%.2fms bytes=%zu\n",
                         read_ms, write_ms, data.size());
        }
    }).detach();
    return true;
}

std::mutex& queue_mutex() {
    static std::mutex mu;
    return mu;
}

void Context::destroy() {
    if (device) {
        save_pipeline_cache();
        {
            std::lock_guard<std::mutex> lk(g_cache_save_mu);
            g_cache_destroyed = true;
        }
        {
            std::lock_guard<std::mutex> qlk(queue_mutex());
            vkDeviceWaitIdle(device);
        }
        if (pipeline_cache && vkDestroyPipelineCache) vkDestroyPipelineCache(device, pipeline_cache, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
    *this = {};
}

std::uint32_t Context::memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags flags) const {
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i)
        if ((type_bits >> i & 1) && (memory.memoryTypes[i].propertyFlags & flags) == flags) return i;
    return UINT32_MAX;
}

VkCommandBuffer Context::begin_one_shot() {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &ai, &cb) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    return cb;
}

bool Context::end_one_shot(VkCommandBuffer cb) {
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    bool ok = false;
    {
        std::lock_guard<std::mutex> qlk(queue_mutex());
        ok = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS;
    }
    vkFreeCommandBuffers(device, pool, 1, &cb);
    return ok;
}

}  // namespace armsvr::vk

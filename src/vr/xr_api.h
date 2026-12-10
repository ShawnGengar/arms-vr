#pragma once
// Dynamic OpenXR 1.0+ loader (XR_NO_PROTOTYPES): resolves functions at runtime via either
// openxr_loader.dll or the Khronos Loader-Runtime Negotiation interface (XR_RUNTIME_JSON /
// HKLM\SOFTWARE\Khronos\OpenXR\1\ActiveRuntime), so no OpenXR SDK import library is required.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <windows.h>
#include <unknwn.h>
#include <vulkan/vulkan.h>

#ifndef XR_NO_PROTOTYPES
#define XR_NO_PROTOTYPES
#endif
#ifndef XR_USE_PLATFORM_WIN32
#define XR_USE_PLATFORM_WIN32
#endif
#ifndef XR_USE_GRAPHICS_API_VULKAN
#define XR_USE_GRAPHICS_API_VULKAN
#endif
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <filesystem>
#include <string>
#include <string_view>

namespace armsvr::xr {

#define ARMSVR_XR_GLOBAL(X) \
    X(xrEnumerateInstanceExtensionProperties) X(xrCreateInstance)

#define ARMSVR_XR_INSTANCE(X) \
    X(xrDestroyInstance) X(xrGetInstanceProperties) X(xrGetSystem) X(xrGetSystemProperties) \
    X(xrEnumerateViewConfigurationViews) X(xrCreateSession) X(xrDestroySession) \
    X(xrCreateReferenceSpace) X(xrDestroySpace) X(xrEnumerateSwapchainFormats) \
    X(xrCreateSwapchain) X(xrDestroySwapchain) X(xrEnumerateSwapchainImages) \
    X(xrAcquireSwapchainImage) X(xrWaitSwapchainImage) X(xrReleaseSwapchainImage) \
    X(xrPollEvent) X(xrBeginSession) X(xrEndSession) \
    X(xrWaitFrame) X(xrBeginFrame) X(xrEndFrame) X(xrLocateViews) X(xrLocateSpace) \
    X(xrCreateActionSet) X(xrDestroyActionSet) X(xrCreateAction) X(xrDestroyAction) \
    X(xrStringToPath) X(xrSuggestInteractionProfileBindings) X(xrAttachSessionActionSets) \
    X(xrCreateActionSpace) X(xrSyncActions) \
    X(xrGetCurrentInteractionProfile) X(xrPathToString) \
    X(xrGetActionStateBoolean) X(xrGetActionStateFloat) X(xrGetActionStateVector2f)

#define ARMSVR_XR_VK_ENABLE2(X) \
    X(xrGetVulkanGraphicsRequirements2KHR) X(xrCreateVulkanInstanceKHR) \
    X(xrGetVulkanGraphicsDevice2KHR) X(xrCreateVulkanDeviceKHR)

#define ARMSVR_XR_VK_ENABLE1(X) \
    X(xrGetVulkanGraphicsRequirementsKHR) X(xrGetVulkanInstanceExtensionsKHR) \
    X(xrGetVulkanDeviceExtensionsKHR) X(xrGetVulkanGraphicsDeviceKHR)

#define ARMSVR_XR_DECLARE(name) extern PFN_##name name;
extern PFN_xrGetInstanceProcAddr xrGetInstanceProcAddr;
ARMSVR_XR_GLOBAL(ARMSVR_XR_DECLARE)
ARMSVR_XR_INSTANCE(ARMSVR_XR_DECLARE)
ARMSVR_XR_VK_ENABLE2(ARMSVR_XR_DECLARE)
ARMSVR_XR_VK_ENABLE1(ARMSVR_XR_DECLARE)
#undef ARMSVR_XR_DECLARE

// Pure helper: parses an OpenXR runtime manifest JSON ("library_path" and optional "name").
bool parse_openxr_runtime_json(std::string_view json_text, const std::filesystem::path& json_dir,
                               std::filesystem::path& out_dll, std::string& out_name);

// Queries XR_RUNTIME_JSON or Windows Registry ActiveRuntime for a friendly display name (empty if none).
std::string detect_openxr_runtime_name();

// Loads xrGetInstanceProcAddr and pre-instance functions (XR_NULL_HANDLE).
bool load_openxr_bootstrap(std::string& runtime_name, std::string& error);

// Loads instance-level OpenXR 1.0 + Vulkan graphics enable functions.
bool load_openxr_instance(XrInstance instance, bool want_vk_enable2, bool want_vk_enable1);

}  // namespace armsvr::xr

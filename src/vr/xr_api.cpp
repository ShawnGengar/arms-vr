#include "vr/xr_api.h"

#include <openxr/openxr_loader_negotiation.h>

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace armsvr::xr {

PFN_xrGetInstanceProcAddr xrGetInstanceProcAddr = nullptr;
#define ARMSVR_XR_DEFINE(name) PFN_##name name = nullptr;
ARMSVR_XR_GLOBAL(ARMSVR_XR_DEFINE)
ARMSVR_XR_INSTANCE(ARMSVR_XR_DEFINE)
ARMSVR_XR_VK_ENABLE2(ARMSVR_XR_DEFINE)
ARMSVR_XR_VK_ENABLE1(ARMSVR_XR_DEFINE)
#undef ARMSVR_XR_DEFINE

namespace {

HMODULE g_xr_module = nullptr;

bool extract_json_string_field(std::string_view json, std::string_view key, std::string& out) {
    out.clear();
    const std::string needle = "\"" + std::string(key) + "\"";
    std::size_t pos = 0;
    while (pos < json.size()) {
        const std::size_t hit = json.find(needle, pos);
        if (hit == std::string_view::npos) return false;
        std::size_t cur = hit + needle.size();
        while (cur < json.size() && std::isspace(static_cast<unsigned char>(json[cur]))) ++cur;
        if (cur >= json.size() || json[cur] != ':') {
            pos = hit + 1;
            continue;
        }
        ++cur;
        while (cur < json.size() && std::isspace(static_cast<unsigned char>(json[cur]))) ++cur;
        if (cur >= json.size() || json[cur] != '"') {
            pos = hit + 1;
            continue;
        }
        ++cur;
        std::string val;
        while (cur < json.size()) {
            const char ch = json[cur++];
            if (ch == '\\' && cur < json.size()) {
                const char esc = json[cur++];
                if (esc == '\\' || esc == '"' || esc == '/') val.push_back(esc);
                else if (esc == 'n') val.push_back('\n');
                else if (esc == 'r') val.push_back('\r');
                else if (esc == 't') val.push_back('\t');
                else val.push_back(esc);
            } else if (ch == '"') {
                out = std::move(val);
                return true;
            } else {
                val.push_back(ch);
            }
        }
        return false;
    }
    return false;
}

std::filesystem::path utf8_to_path(std::string_view utf8) {
    if (utf8.empty()) return {};
    const int need = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (need <= 0) return std::filesystem::path(std::string(utf8));
    std::wstring wide(static_cast<std::size_t>(need), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), wide.data(), need);
    return std::filesystem::path(wide);
}

std::string path_to_utf8(const std::filesystem::path& p) {
    const std::wstring w = p.wstring();
    if (w.empty()) return {};
    const int need = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (need <= 0) return p.string();
    std::string out(static_cast<std::size_t>(need), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), need, nullptr, nullptr);
    return out;
}

std::filesystem::path find_active_runtime_json() {
    if (const char* env = std::getenv("XR_RUNTIME_JSON"); env && env[0]) {
        std::filesystem::path p = utf8_to_path(env);
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) return p;
    }
    wchar_t buf[MAX_PATH * 4]{};
    DWORD bytes = sizeof(buf);
    const LONG rc = RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Khronos\\OpenXR\\1", L"ActiveRuntime",
                                 RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ, nullptr, buf, &bytes);
    if (rc == ERROR_SUCCESS && buf[0]) return std::filesystem::path(buf);
    return {};
}

bool read_file_text(const std::filesystem::path& p, std::string& out) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    std::ostringstream oss;
    oss << in.rdbuf();
    out = oss.str();
    return true;
}

template <class Fn> void resolve_xr(XrInstance inst, const char* name, Fn& fn) {
    PFN_xrVoidFunction raw = nullptr;
    if (xrGetInstanceProcAddr && XR_SUCCEEDED(xrGetInstanceProcAddr(inst, name, &raw)))
        fn = reinterpret_cast<Fn>(raw);
    else
        fn = nullptr;
}

}  // namespace

bool parse_openxr_runtime_json(std::string_view json_text, const std::filesystem::path& json_dir,
                               std::filesystem::path& out_dll, std::string& out_name) {
    out_dll.clear();
    out_name.clear();
    std::string lib_str;
    if (!extract_json_string_field(json_text, "library_path", lib_str) || lib_str.empty()) return false;
    (void)extract_json_string_field(json_text, "name", out_name);
    std::filesystem::path p = utf8_to_path(lib_str);
    if (p.is_relative() && !json_dir.empty()) p = (json_dir / p).lexically_normal();
    out_dll = p;
    return true;
}

std::string detect_openxr_runtime_name() {
    const std::filesystem::path json_path = find_active_runtime_json();
    if (json_path.empty()) return {};
    std::string text;
    if (!read_file_text(json_path, text)) return path_to_utf8(json_path.filename());
    std::filesystem::path dll;
    std::string name;
    if (!parse_openxr_runtime_json(text, json_path.parent_path(), dll, name))
        return path_to_utf8(json_path.filename());
    if (!name.empty()) return name;
    return path_to_utf8(dll.stem());
}

bool load_openxr_bootstrap(std::string& runtime_name, std::string& error) {
    runtime_name.clear();
    error.clear();
    if (xrGetInstanceProcAddr && xrCreateInstance) {
        runtime_name = detect_openxr_runtime_name();
        if (runtime_name.empty()) runtime_name = "OpenXR";
        return true;
    }

    auto reset_globals = [] {
        xrGetInstanceProcAddr = nullptr;
#define ARMSVR_XR_CLR(name) name = nullptr;
        ARMSVR_XR_GLOBAL(ARMSVR_XR_CLR)
        ARMSVR_XR_INSTANCE(ARMSVR_XR_CLR)
        ARMSVR_XR_VK_ENABLE2(ARMSVR_XR_CLR)
        ARMSVR_XR_VK_ENABLE1(ARMSVR_XR_CLR)
#undef ARMSVR_XR_CLR
    };

    // 1. Optional openxr_loader.dll (honors API layers if shipped next to executable).
    if (const char* env_loader = std::getenv("ARMSVR_OPENXR_LOADER"); env_loader && env_loader[0]) {
        g_xr_module = LoadLibraryW(utf8_to_path(env_loader).c_str());
    }
    if (!g_xr_module) g_xr_module = LoadLibraryA("openxr_loader.dll");
    if (g_xr_module) {
        xrGetInstanceProcAddr = reinterpret_cast<PFN_xrGetInstanceProcAddr>(
            reinterpret_cast<void*>(GetProcAddress(g_xr_module, "xrGetInstanceProcAddr")));
        if (xrGetInstanceProcAddr) {
            runtime_name = detect_openxr_runtime_name();
            if (runtime_name.empty()) runtime_name = "openxr_loader.dll";
        } else {
            FreeLibrary(g_xr_module);
            g_xr_module = nullptr;
        }
    }

    // 2. Direct Khronos Loader-Runtime interface via XR_RUNTIME_JSON / Windows Registry ActiveRuntime.
    if (!xrGetInstanceProcAddr) {
        const std::filesystem::path json_path = find_active_runtime_json();
        if (json_path.empty()) {
            error = "no OpenXR ActiveRuntime registered (install/launch Meta Link, Virtual Desktop, or SteamVR)";
            return false;
        }
        std::string text;
        if (!read_file_text(json_path, text)) {
            error = "cannot read OpenXR runtime manifest: " + path_to_utf8(json_path);
            return false;
        }
        std::filesystem::path dll_path;
        std::string parsed_name;
        if (!parse_openxr_runtime_json(text, json_path.parent_path(), dll_path, parsed_name)) {
            error = "invalid OpenXR runtime manifest: " + path_to_utf8(json_path);
            return false;
        }
        runtime_name = !parsed_name.empty() ? parsed_name : path_to_utf8(dll_path.stem());
        const std::wstring dll_w = dll_path.wstring();
        g_xr_module = LoadLibraryExW(dll_w.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!g_xr_module) g_xr_module = LoadLibraryW(dll_w.c_str());
        if (!g_xr_module) {
            error = "cannot load OpenXR runtime DLL: " + path_to_utf8(dll_path);
            return false;
        }
        auto neg = reinterpret_cast<PFN_xrNegotiateLoaderRuntimeInterface>(
            reinterpret_cast<void*>(GetProcAddress(g_xr_module, "xrNegotiateLoaderRuntimeInterface")));
        if (!neg) {
            FreeLibrary(g_xr_module);
            g_xr_module = nullptr;
            error = "OpenXR runtime DLL lacks xrNegotiateLoaderRuntimeInterface";
            return false;
        }
        XrNegotiateLoaderInfo li{};
        li.structType = XR_LOADER_INTERFACE_STRUCT_LOADER_INFO;
        li.structVersion = XR_LOADER_INFO_STRUCT_VERSION;
        li.structSize = sizeof(li);
        li.minInterfaceVersion = XR_CURRENT_LOADER_RUNTIME_VERSION;
        li.maxInterfaceVersion = XR_CURRENT_LOADER_RUNTIME_VERSION;
        li.minApiVersion = XR_MAKE_VERSION(1, 0, 0);
        li.maxApiVersion = XR_CURRENT_API_VERSION;

        XrNegotiateRuntimeRequest rr{};
        rr.structType = XR_LOADER_INTERFACE_STRUCT_RUNTIME_REQUEST;
        rr.structVersion = XR_RUNTIME_INFO_STRUCT_VERSION;
        rr.structSize = sizeof(rr);
        const XrResult r = neg(&li, &rr);
        if (XR_FAILED(r) || !rr.getInstanceProcAddr) {
            FreeLibrary(g_xr_module);
            g_xr_module = nullptr;
            error = "xrNegotiateLoaderRuntimeInterface failed (" + std::to_string(static_cast<int>(r)) + ")";
            return false;
        }
        xrGetInstanceProcAddr = rr.getInstanceProcAddr;
    }

#define ARMSVR_XR_LOAD_GLOBAL(name) resolve_xr(XR_NULL_HANDLE, #name, name);
    ARMSVR_XR_GLOBAL(ARMSVR_XR_LOAD_GLOBAL)
#undef ARMSVR_XR_LOAD_GLOBAL

    if (!xrCreateInstance || !xrEnumerateInstanceExtensionProperties) {
        reset_globals();
        error = "failed to resolve xrCreateInstance from OpenXR runtime";
        return false;
    }
    return true;
}

bool load_openxr_instance(XrInstance instance, bool want_vk_enable2, bool want_vk_enable1) {
    if (!xrGetInstanceProcAddr || instance == XR_NULL_HANDLE) return false;
#define ARMSVR_XR_LOAD_INST(name) resolve_xr(instance, #name, name);
    ARMSVR_XR_INSTANCE(ARMSVR_XR_LOAD_INST)
    if (want_vk_enable2) {
        ARMSVR_XR_VK_ENABLE2(ARMSVR_XR_LOAD_INST)
    }
    if (want_vk_enable1) {
        ARMSVR_XR_VK_ENABLE1(ARMSVR_XR_LOAD_INST)
    }
#undef ARMSVR_XR_LOAD_INST
    const bool vk2_ok = want_vk_enable2 && xrGetVulkanGraphicsRequirements2KHR && xrCreateVulkanInstanceKHR &&
                        xrGetVulkanGraphicsDevice2KHR && xrCreateVulkanDeviceKHR;
    const bool vk1_ok = want_vk_enable1 && xrGetVulkanGraphicsRequirementsKHR && xrGetVulkanInstanceExtensionsKHR &&
                        xrGetVulkanDeviceExtensionsKHR && xrGetVulkanGraphicsDeviceKHR;
    return xrDestroyInstance && xrGetSystem && xrEnumerateViewConfigurationViews && xrCreateSession &&
           xrCreateReferenceSpace && xrCreateSwapchain && xrEnumerateSwapchainImages && xrAcquireSwapchainImage &&
           xrWaitSwapchainImage && xrReleaseSwapchainImage && xrPollEvent && xrBeginSession && xrEndSession &&
           xrWaitFrame && xrBeginFrame && xrEndFrame && xrLocateViews && xrLocateSpace &&
           (vk2_ok || vk1_ok);
}

}  // namespace armsvr::xr

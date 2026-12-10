// Full OpenXR 1.0 + Vulkan backend for Meta Quest 3 (and any Khronos OpenXR runtime).
// Dynamically loaded through vr/xr_api.*: no external OpenXR SDK import library needed.
#include "vr/xr_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "core/guest.h"
#include "gfx/nvn/nvn_shim.h"
#include "gfx/vk/present_shaders_spv.h"
#include "gfx/vk/vk_context.h"
#include "runtime/host_settings.h"
#include "vr/xr_runtime.h"

namespace armsvr {
namespace {

const char* xr_session_state_name(XrSessionState s) {
    switch (s) {
        case XR_SESSION_STATE_UNKNOWN: return "UNKNOWN";
        case XR_SESSION_STATE_IDLE: return "IDLE";
        case XR_SESSION_STATE_READY: return "READY";
        case XR_SESSION_STATE_SYNCHRONIZED: return "SYNCHRONIZED";
        case XR_SESSION_STATE_VISIBLE: return "VISIBLE";
        case XR_SESSION_STATE_FOCUSED: return "FOCUSED";
        case XR_SESSION_STATE_STOPPING: return "STOPPING";
        case XR_SESSION_STATE_LOSS_PENDING: return "LOSS_PENDING";
        case XR_SESSION_STATE_EXITING: return "EXITING";
        default: return "OTHER";
    }
}

const char* vk_format_name(std::int64_t fmt) {
    switch (fmt) {
        case VK_FORMAT_R8G8B8A8_SRGB: return "VK_FORMAT_R8G8B8A8_SRGB";
        case VK_FORMAT_B8G8R8A8_SRGB: return "VK_FORMAT_B8G8R8A8_SRGB";
        case VK_FORMAT_R8G8B8A8_UNORM: return "VK_FORMAT_R8G8B8A8_UNORM";
        case VK_FORMAT_B8G8R8A8_UNORM: return "VK_FORMAT_B8G8R8A8_UNORM";
        default: return "VK_FORMAT_OTHER";
    }
}

bool is_srgb_vk_format(std::int64_t fmt) {
    return fmt == VK_FORMAT_R8G8B8A8_SRGB || fmt == VK_FORMAT_B8G8R8A8_SRGB;
}

struct VrBlitPushConstants {
    float src_w, src_h;
    float crop_x, crop_y;
    float crop_w, crop_h;
    float srgb_decode;
    float gamma_power;
    float fxaa_enable;
    float sharpen_amount;
};

constexpr float kCinemaQuadDistanceM = 2.50f;
constexpr float kCinemaQuadYOffsetM = 0.15f;
constexpr float kCinemaQuadWidthM = 2.45f;
constexpr float kCinemaQuadHeightM = 1.38f;

// Floating transparent 2D HUD quad rendered on top of StereoProjection during FirstPerson6Dof.
// Placed in VIEW space at 2.40 m (~41 deg x 24 deg FOV, slightly raised) so the pre-match 3-ARMS
// picker, health/Rush meters, and bottom tutorial pop-ups sit completely legible inside Quest 3's
// sweet spot without clipping on the edges.
constexpr float kHudQuadDistanceM = 2.40f;
constexpr float kHudQuadYOffsetM = 0.04f;
constexpr float kHudQuadWidthM = 1.80f;
constexpr float kHudQuadHeightM = 1.0125f;

float stereo_gamma_power() {
    float g = host_vr_stereo_gamma();
    if (const char* e = std::getenv("ARMSVR_STEREO_GAMMA"); e && e[0]) {
        char* end = nullptr;
        const float v = std::strtof(e, &end);
        if (end != e && std::isfinite(v)) g = v;
    }
    return std::clamp(g, 0.5f, 2.0f);
}

XrPosef to_xr_pose(const Pose& p) {
    XrPosef r{};
    r.orientation = {p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w};
    r.position = {p.position.x, p.position.y, p.position.z};
    return r;
}

XrFovf to_xr_fov(const FovTan& f) {
    XrFovf r{};
    r.angleLeft = std::atan(f.left);
    r.angleRight = std::atan(f.right);
    r.angleUp = std::atan(f.up);
    r.angleDown = std::atan(f.down);
    return r;
}

Pose to_arms_pose(const XrPosef& p) {
    return {{p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w},
            {p.position.x, p.position.y, p.position.z}};
}

Quat normalize_quat(const Quat& q) {
    const float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (len < 1e-6f) return {0, 0, 0, 1};
    return {q.x / len, q.y / len, q.z / len, q.w / len};
}

Pose midpoint_pose(const Pose& a, const Pose& b) {
    const float dot = a.orientation.x * b.orientation.x + a.orientation.y * b.orientation.y +
                      a.orientation.z * b.orientation.z + a.orientation.w * b.orientation.w;
    const float sign = dot < 0.0f ? -1.0f : 1.0f;
    const Quat q = normalize_quat({a.orientation.x + sign * b.orientation.x, a.orientation.y + sign * b.orientation.y,
                                   a.orientation.z + sign * b.orientation.z, a.orientation.w + sign * b.orientation.w});
    return {q,
            {0.5f * (a.position.x + b.position.x), 0.5f * (a.position.y + b.position.y),
             0.5f * (a.position.z + b.position.z)}};
}

std::vector<std::string> split_space_tokens(const char* s) {
    std::vector<std::string> out;
    if (!s) return out;
    std::string cur;
    for (const char* p = s; *p; ++p) {
        if (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
            if (!cur.empty()) {
                out.push_back(std::move(cur));
                cur.clear();
            }
        } else {
            cur.push_back(*p);
        }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

void cmd_barrier_image(VkCommandBuffer cb, VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                       VkPipelineStageFlags src_s, VkAccessFlags src_a, VkPipelineStageFlags dst_s, VkAccessFlags dst_a) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = src_a;
    b.dstAccessMask = dst_a;
    b.oldLayout = old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, src_s, dst_s, 0, 0, nullptr, 0, nullptr, 1, &b);
}

struct XrSwapchainData {
    XrSwapchain handle = XR_NULL_HANDLE;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    bool rendered_this_frame = false;
};

class OpenXr final : public XrRuntime {
public:
    ~OpenXr() override { shutdown(); }

    void shutdown() override {
        if (shutting_down_.exchange(true, std::memory_order_acq_rel)) return;
        exit_requested_.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu_);
        vk::set_external_vulkan_hooks(nullptr);
        if (frame_begun_ && session_ != XR_NULL_HANDLE && xr::xrEndFrame) {
            XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
            ei.displayTime = predicted_time_;
            ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
            ei.layerCount = 0;
            ei.layers = nullptr;
            {
                std::lock_guard<std::mutex> qlk(vk::queue_mutex());
                xr::xrEndFrame(session_, &ei);
            }
            frame_begun_ = false;
        }
        if (session_running_ && session_ != XR_NULL_HANDLE && xr::xrEndSession) {
            XrResult r = XR_SUCCESS;
            {
                std::lock_guard<std::mutex> qlk(vk::queue_mutex());
                r = xr::xrEndSession(session_);
            }
            if (r != XR_SUCCESS) log("OpenXR: shutdown xrEndSession -> %d", static_cast<int>(r));
            session_running_ = false;
        }
        destroy_session_objects_locked();
        if (instance_ != XR_NULL_HANDLE && xr::xrDestroyInstance) {
            xr::xrDestroyInstance(instance_);
            instance_ = XR_NULL_HANDLE;
        }
        log("OpenXR: clean shutdown complete");
    }

    bool init() {
        std::string err;
        if (!xr::load_openxr_bootstrap(runtime_name_, err)) {
            log("OpenXR bootstrap failed: %s", err.c_str());
            return false;
        }

        std::uint32_t ext_count = 0;
        const XrResult er = xr::xrEnumerateInstanceExtensionProperties(nullptr, 0, &ext_count, nullptr);
        if (XR_FAILED(er)) {
            log("OpenXR: xrEnumerateInstanceExtensionProperties failed (%d)", static_cast<int>(er));
            return false;
        }
        std::vector<XrExtensionProperties> exts(ext_count, {XR_TYPE_EXTENSION_PROPERTIES});
        if (ext_count > 0)
            xr::xrEnumerateInstanceExtensionProperties(nullptr, ext_count, &ext_count, exts.data());

        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME) == 0) has_vk_enable2_ = true;
            if (std::strcmp(e.extensionName, XR_KHR_VULKAN_ENABLE_EXTENSION_NAME) == 0) has_vk_enable1_ = true;
        }
        if (!has_vk_enable2_ && !has_vk_enable1_) {
            log("OpenXR runtime '%s' does not support XR_KHR_vulkan_enable2 or XR_KHR_vulkan_enable",
                runtime_name_.c_str());
            return false;
        }

        std::vector<const char*> req_exts;
        req_exts.push_back(has_vk_enable2_ ? XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME : XR_KHR_VULKAN_ENABLE_EXTENSION_NAME);

        XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
        std::strncpy(ci.applicationInfo.applicationName, "arms-vr", XR_MAX_APPLICATION_NAME_SIZE - 1);
        ci.applicationInfo.applicationVersion = 1;
        std::strncpy(ci.applicationInfo.engineName, "arms-vr", XR_MAX_ENGINE_NAME_SIZE - 1);
        ci.applicationInfo.apiVersion = XR_MAKE_VERSION(1, 0, 0);
        ci.enabledExtensionCount = static_cast<std::uint32_t>(req_exts.size());
        ci.enabledExtensionNames = req_exts.data();
        const XrResult ci_res = xr::xrCreateInstance(&ci, &instance_);
        if (XR_FAILED(ci_res) || instance_ == XR_NULL_HANDLE) {
            log("OpenXR: xrCreateInstance failed (%d)", static_cast<int>(ci_res));
            return false;
        }
        if (!xr::load_openxr_instance(instance_, has_vk_enable2_, has_vk_enable1_)) {
            log("OpenXR: failed loading instance procedures");
            return false;
        }

        XrSystemGetInfo si{XR_TYPE_SYSTEM_GET_INFO};
        si.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
        const XrResult gs_res = xr::xrGetSystem(instance_, &si, &system_);
        if (XR_FAILED(gs_res) || system_ == XR_NULL_SYSTEM_ID) {
            log("OpenXR: xrGetSystem(HMD) failed (%d) - headset not connected/active", static_cast<int>(gs_res));
            return false;
        }

        XrSystemProperties props{XR_TYPE_SYSTEM_PROPERTIES};
        if (XR_SUCCEEDED(xr::xrGetSystemProperties(instance_, system_, &props)) && props.systemName[0])
            system_name_ = props.systemName;
        else
            system_name_ = runtime_name_;

        std::uint32_t n = 0;
        xr::xrEnumerateViewConfigurationViews(instance_, system_, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &n, nullptr);
        if (n < 2) {
            log("OpenXR: expected >= 2 stereo views, got %u", n);
            return false;
        }
        std::vector<XrViewConfigurationView> views(n, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
        xr::xrEnumerateViewConfigurationViews(instance_, system_, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, n, &n,
                                              views.data());
        for (int e = 0; e < 2; ++e) {
            view_cfg_[e] = views[e];
            eye_w_[e] = std::clamp(views[e].recommendedImageRectWidth, 512u,
                                   views[e].maxImageRectWidth ? views[e].maxImageRectWidth : 4096u);
            eye_h_[e] = std::clamp(views[e].recommendedImageRectHeight, 512u,
                                   views[e].maxImageRectHeight ? views[e].maxImageRectHeight : 4096u);
            located_views_[e].pose.orientation = {0.0f, 0.0f, 0.0f, 1.0f};
            located_views_[e].pose.position = {e == 0 ? -0.032f : 0.032f, 0.0f, 0.0f};
            located_views_[e].fov = {-0.8f, 0.8f, 0.8f, -0.8f};
        }

        if (has_vk_enable2_ && xr::xrGetVulkanGraphicsRequirements2KHR) {
            XrGraphicsRequirementsVulkan2KHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR};
            const XrResult rr = xr::xrGetVulkanGraphicsRequirements2KHR(instance_, system_, &req);
            if (XR_FAILED(rr)) {
                log("OpenXR: xrGetVulkanGraphicsRequirements2KHR failed (%d)", static_cast<int>(rr));
                return false;
            }
        } else if (has_vk_enable1_ && xr::xrGetVulkanGraphicsRequirementsKHR) {
            XrGraphicsRequirementsVulkanKHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN_KHR};
            const XrResult rr = xr::xrGetVulkanGraphicsRequirementsKHR(instance_, system_, &req);
            if (XR_FAILED(rr)) {
                log("OpenXR: xrGetVulkanGraphicsRequirementsKHR failed (%d)", static_cast<int>(rr));
                return false;
            }
        }

        install_vulkan_hooks();
        log("OpenXR: runtime='%s' system='%s', %u views, %ux%u per eye (%s)", runtime_name_.c_str(),
            system_name_.c_str(), n, eye_w_[0], eye_h_[0],
            has_vk_enable2_ ? "KHR_vulkan_enable2" : "KHR_vulkan_enable");
        return true;
    }

    const char* name() const override { return system_name_.empty() ? "OpenXR" : system_name_.c_str(); }
    bool is_openxr() const override { return true; }
    bool exit_requested() const override { return exit_requested_.load(std::memory_order_acquire); }
    bool is_frame_begun() const override { return frame_begun_; }
    bool is_session_running() const override { return session_running_; }
    bool is_session_focused() const override { return session_state_ == XR_SESSION_STATE_FOCUSED; }
    std::uint32_t eye_width() const override { return eye_w_[0]; }
    std::uint32_t eye_height() const override { return eye_h_[0]; }

    bool attach_vulkan(vk::Context& ctx, std::uint32_t cinema_w, std::uint32_t cinema_h, std::string& error) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutting_down_.load(std::memory_order_acquire)) return error = "shutting down", false;
        ctx_ = &ctx;

        // Dedicated Vulkan command pool + ring of command buffers/fences for OpenXR swapchain blits
        // (allows pipelined async submission without stalling CPU on vkWaitForFences every blit).
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = ctx.queue_family;
        if (vkCreateCommandPool(ctx.device, &pci, nullptr, &blit_pool_) != VK_SUCCESS) {
            error = "vkCreateCommandPool (OpenXR blit) failed";
            return false;
        }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = blit_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = kBlitSlots;
        if (vkAllocateCommandBuffers(ctx.device, &cbai, blit_cb_) != VK_SUCCESS) {
            error = "vkAllocateCommandBuffers (OpenXR blit) failed";
            return false;
        }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        for (std::uint32_t i = 0; i < kBlitSlots; ++i) {
            if (vkCreateFence(ctx.device, &fci, nullptr, &blit_fence_[i]) != VK_SUCCESS) {
                error = "vkCreateFence (OpenXR blit) failed";
                return false;
            }
            blit_fence_pending_[i] = false;
        }
        blit_slot_ = 0;

        XrGraphicsBindingVulkan2KHR binding{XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR};
        binding.instance = ctx.instance;
        binding.physicalDevice = ctx.physical;
        binding.device = ctx.device;
        binding.queueFamilyIndex = ctx.queue_family;
        binding.queueIndex = 0;

        XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
        sci.next = &binding;
        sci.systemId = system_;
        const XrResult sr = xr::xrCreateSession(instance_, &sci, &session_);
        if (XR_FAILED(sr) || session_ == XR_NULL_HANDLE) {
            error = "xrCreateSession failed (" + std::to_string(static_cast<int>(sr)) + ")";
            return false;
        }

        auto make_space = [&](XrReferenceSpaceType t, XrSpace& out) -> bool {
            XrReferenceSpaceCreateInfo rsci{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
            rsci.referenceSpaceType = t;
            rsci.poseInReferenceSpace.orientation = {0, 0, 0, 1};
            const XrResult rr = xr::xrCreateReferenceSpace(session_, &rsci, &out);
            if (rr != XR_SUCCESS) log("OpenXR: xrCreateReferenceSpace(%d) -> %d", static_cast<int>(t), static_cast<int>(rr));
            return XR_SUCCEEDED(rr);
        };
        if (!make_space(XR_REFERENCE_SPACE_TYPE_LOCAL, local_space_) ||
            !make_space(XR_REFERENCE_SPACE_TYPE_VIEW, view_space_)) {
            error = "xrCreateReferenceSpace failed";
            return false;
        }

        if (!create_swapchains(cinema_w, cinema_h, error)) return false;
        create_blit_pipeline_locked();
        if (!create_actions(error)) return false;

        log("OpenXR: session + swapchains created (%ux%u stereo, %ux%u cinema, format=%s [%lld], shader_blit=%s, fxaa_pipe=%s, srgb_decode=%d)",
            eye_w_[0], eye_h_[0], cinema_sc_.width, cinema_sc_.height, vk_format_name(swapchain_format_),
            static_cast<long long>(swapchain_format_), blit_pipe_ ? "on" : "fallback",
            blit_fxaa_pipe_ ? "ready" : "off", is_srgb_vk_format(swapchain_format_) ? 1 : 0);

        // Immediately drain any initial IDLE/READY events emitted at session creation.
        poll_events_locked();
        return true;
    }

    void detach_vulkan() override {
        std::lock_guard<std::mutex> lk(mu_);
        destroy_session_objects_locked();
        ctx_ = nullptr;
    }

    bool poll(XrFrame& out) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutting_down_.load(std::memory_order_acquire) || instance_ == XR_NULL_HANDLE ||
            session_ == XR_NULL_HANDLE) {
            out = {};
            return false;
        }

        poll_events_locked();
        out.session_running = session_running_;
        if (!session_running_ || exit_requested_.load(std::memory_order_acquire)) {
            out.valid = false;
            out.should_render = false;
            return false;
        }

        if (frame_begun_) end_frame_locked(false);

        XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO};
        XrFrameState fs{XR_TYPE_FRAME_STATE};
        const auto xr_wait_t0 = std::chrono::steady_clock::now();
        const XrResult wr = xr::xrWaitFrame(session_, &wi, &fs);
        const auto xr_wait_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - xr_wait_t0).count());
        nvn::record_xr_wait_ns(xr_wait_ns);
        if (wr != XR_SUCCESS) {
            if (wait_err_logs_++ < 10) log("OpenXR: xrWaitFrame -> %d", static_cast<int>(wr));
            if (XR_FAILED(wr)) {
                out.valid = false;
                out.should_render = false;
                return false;
            }
        }

        XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};
        XrResult br = XR_SUCCESS;
        {
            std::lock_guard<std::mutex> qlk(vk::queue_mutex());
            br = xr::xrBeginFrame(session_, &bi);
        }
        if (br != XR_SUCCESS) {
            if (begin_err_logs_++ < 10) log("OpenXR: xrBeginFrame -> %d", static_cast<int>(br));
            if (XR_FAILED(br)) {
                out.valid = false;
                out.should_render = false;
                return false;
            }
        }
        frame_begun_ = true;
        predicted_time_ = fs.predictedDisplayTime;
        should_render_ = (fs.shouldRender != XR_FALSE);
        for (int e = 0; e < 2; ++e) eye_sc_[e].rendered_this_frame = false;
        cinema_sc_.rendered_this_frame = false;
        hud_sc_.rendered_this_frame = false;

        float dt = 1.0f / 90.0f;
        if (has_prev_time_ && predicted_time_ > prev_time_) {
            dt = static_cast<float>(static_cast<double>(predicted_time_ - prev_time_) / 1e9);
            dt = std::clamp(dt, 1.0f / 240.0f, 1.0f / 20.0f);
        } else if (fs.predictedDisplayPeriod > 0) {
            dt = std::clamp(static_cast<float>(static_cast<double>(fs.predictedDisplayPeriod) / 1e9), 1.0f / 240.0f,
                            1.0f / 20.0f);
        }
        prev_time_ = predicted_time_;
        has_prev_time_ = true;
        out.dt = dt;
        out.should_render = should_render_;

        XrViewLocateInfo vli{XR_TYPE_VIEW_LOCATE_INFO};
        vli.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        vli.displayTime = predicted_time_;
        vli.space = local_space_;
        XrViewState vs{XR_TYPE_VIEW_STATE};
        std::array<XrView, 2> views{{{XR_TYPE_VIEW}, {XR_TYPE_VIEW}}};
        std::uint32_t vc = 2;
        const XrResult lr = xr::xrLocateViews(session_, &vli, &vs, 2, &vc, views.data());
        if (lr != XR_SUCCESS && locate_err_logs_++ < 10) {
            log("OpenXR: xrLocateViews -> %d", static_cast<int>(lr));
        }
        const bool view_valid = XR_SUCCEEDED(lr) && vc >= 2 &&
                                (vs.viewStateFlags & (XR_VIEW_STATE_POSITION_VALID_BIT | XR_VIEW_STATE_ORIENTATION_VALID_BIT)) ==
                                    (XR_VIEW_STATE_POSITION_VALID_BIT | XR_VIEW_STATE_ORIENTATION_VALID_BIT);
        const bool view_tracked =
            view_valid &&
            (vs.viewStateFlags & (XR_VIEW_STATE_POSITION_TRACKED_BIT | XR_VIEW_STATE_ORIENTATION_TRACKED_BIT)) ==
                (XR_VIEW_STATE_POSITION_TRACKED_BIT | XR_VIEW_STATE_ORIENTATION_TRACKED_BIT);
        out.valid = view_valid;
        if (view_valid) {
            for (int e = 0; e < 2; ++e) {
                located_views_[e] = views[e];
                out.eye_pose[e] = to_arms_pose(views[e].pose);
                out.eye_fov[e] = fov_tan_from_angles(views[e].fov.angleLeft, views[e].fov.angleRight,
                                                     views[e].fov.angleUp, views[e].fov.angleDown);
            }
            out.head_pose = midpoint_pose(out.eye_pose[0], out.eye_pose[1]);
            last_head_pose_ = out.head_pose;
            has_last_head_pose_ = true;

            const bool focused = (session_state_ == XR_SESSION_STATE_FOCUSED);
            if (focused) ++focused_frames_;
            const bool pose_non_default = std::fabs(out.head_pose.position.x) > 1e-4f ||
                                          std::fabs(out.head_pose.position.y) > 1e-4f ||
                                          std::fabs(out.head_pose.position.z) > 1e-4f;
            // Some runtimes (e.g. VirtualDesktopXR) report a stale pre-focus floor pose (y ~ -1.6m) during
            // READY/SYNCHRONIZED or the first frames of FOCUSED before streaming real HMD tracking. Re-anchor
            // automatically once real FOCUSED tracking arrives (or if HMD height jumps >0.30m in the first ~2s).
            const bool need_focused_reanchor =
                focused && !cinema_anchored_while_focused_ && (view_tracked || focused_frames_ >= 30u) &&
                (pose_non_default || focused_frames_ >= 30u);
            const bool startup_height_jump =
                focused && cinema_anchored_while_focused_ && !cinema_startup_jump_recentered_ &&
                focused_frames_ <= 180u && view_tracked &&
                std::fabs(out.head_pose.position.y - cinema_anchored_head_y_) > 0.30f;

            if (!cinema_quad_anchored_ || need_focused_reanchor || startup_height_jump ||
                cinema_quad_recenter_requested_.exchange(false, std::memory_order_acq_rel)) {
                anchor_cinema_quad_locked(out.head_pose);
                cinema_anchored_head_y_ = out.head_pose.position.y;
                if (focused && (view_tracked || focused_frames_ >= 30u)) {
                    if (startup_height_jump) cinema_startup_jump_recentered_ = true;
                    cinema_anchored_while_focused_ = true;
                }
            }
        }

        poll_actions_locked(out);
        return true;
    }

    void recenter_cinema_quad() override {
        cinema_quad_recenter_requested_.store(true, std::memory_order_release);
    }

    bool blit_eye_to_swapchain(int eye, VkImage src, VkExtent2D src_size, VkRect2D crop,
                               VkImageLayout src_layout, VkImageView src_view = VK_NULL_HANDLE) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutting_down_.load(std::memory_order_acquire) || eye < 0 || eye > 1 || !frame_begun_ || !should_render_)
            return false;
        const bool fxaa = host_vr_fxaa();
        const float sharpen = host_vr_sharpening() ? 0.45f : 0.0f;
        return blit_into_swapchain_locked(eye_sc_[eye], eye == 0 ? "eye0" : "eye1", logged_blit_eye_[eye], src,
                                          src_size, crop, src_layout, src_view, stereo_gamma_power(), false, fxaa,
                                          sharpen);
    }

    bool blit_cinema_to_swapchain(VkImage src, VkExtent2D src_size, VkRect2D crop, VkImageLayout src_layout,
                                  VkImageView src_view = VK_NULL_HANDLE) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutting_down_.load(std::memory_order_acquire) || !frame_begun_ || !should_render_) return false;
        if (quad_rejected_) {
            const bool ok0 =
                blit_into_swapchain_locked(eye_sc_[0], "eye0", logged_blit_eye_[0], src, src_size, crop, src_layout,
                                           src_view, 1.0f);
            const bool ok1 =
                blit_into_swapchain_locked(eye_sc_[1], "eye1", logged_blit_eye_[1], src, src_size, crop, src_layout,
                                           src_view, 1.0f);
            return ok0 && ok1;
        }
        return blit_into_swapchain_locked(cinema_sc_, "cinema", logged_blit_cinema_, src, src_size, crop, src_layout,
                                          src_view, 1.0f);
    }

    bool blit_hud_to_swapchain(VkImage src, VkExtent2D src_size, VkRect2D crop, VkImageLayout src_layout,
                               VkImageView src_view = VK_NULL_HANDLE) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutting_down_.load(std::memory_order_acquire) || !frame_begun_ || !should_render_ || hud_quad_rejected_ ||
            hud_sc_.handle == XR_NULL_HANDLE)
            return false;
        return blit_into_swapchain_locked(hud_sc_, "hud", logged_blit_hud_, src, src_size, crop, src_layout, src_view,
                                          1.0f, true);
    }

    void end_frame(bool stereo_3d, const Pose* rendered_eye_poses = nullptr,
                   const FovTan* rendered_eye_fovs = nullptr) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutting_down_.load(std::memory_order_acquire)) return;
        end_frame_locked(stereo_3d, rendered_eye_poses, rendered_eye_fovs);
    }

private:
    void anchor_cinema_quad_locked(const Pose& head_pose) {
        cinema_quad_pose_ = cinema_quad_pose_from_head(head_pose, kCinemaQuadDistanceM, kCinemaQuadYOffsetM);
        cinema_quad_anchored_ = true;
        const float yaw_deg = pose_yaw_radians(head_pose.orientation) * 57.2957795f;
        log("OpenXR: Cinema2D quad anchored at y=%.2fm (head+%.2fm, dist=%.2fm) yaw=%.1fdeg pos=(%.2f,%.2f,%.2f) size=%.2fx%.2fm",
            cinema_quad_pose_.position.y, kCinemaQuadYOffsetM, kCinemaQuadDistanceM, yaw_deg,
            cinema_quad_pose_.position.x, cinema_quad_pose_.position.y, cinema_quad_pose_.position.z,
            kCinemaQuadWidthM, kCinemaQuadHeightM);
    }

    void end_frame_locked(bool stereo_3d, const Pose* rendered_eye_poses = nullptr,
                          const FovTan* rendered_eye_fovs = nullptr) {
        if (!frame_begun_ || session_ == XR_NULL_HANDLE) return;
        std::vector<const XrCompositionLayerBaseHeader*> layers;
        XrCompositionLayerProjection proj{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
        XrCompositionLayerProjectionView proj_views[2] = {{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
                                                          {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW}};
        XrCompositionLayerQuad quad{XR_TYPE_COMPOSITION_LAYER_QUAD};
        XrCompositionLayerQuad hud_quad{XR_TYPE_COMPOSITION_LAYER_QUAD};

        const char* submitted_kind = "empty";
        bool submitted_stereo = false;
        if (should_render_) {
            if ((stereo_3d || quad_rejected_) && eye_sc_[0].rendered_this_frame && eye_sc_[1].rendered_this_frame) {
                for (int e = 0; e < 2; ++e) {
                    proj_views[e].pose =
                        (stereo_3d && rendered_eye_poses) ? to_xr_pose(rendered_eye_poses[e]) : located_views_[e].pose;
                    proj_views[e].fov =
                        (stereo_3d && rendered_eye_fovs) ? to_xr_fov(rendered_eye_fovs[e]) : located_views_[e].fov;
                    proj_views[e].subImage.swapchain = eye_sc_[e].handle;
                    proj_views[e].subImage.imageRect = {{0, 0},
                                                        {static_cast<std::int32_t>(eye_sc_[e].width),
                                                         static_cast<std::int32_t>(eye_sc_[e].height)}};
                    proj_views[e].subImage.imageArrayIndex = 0;
                }
                proj.layerFlags = 0;
                proj.space = local_space_;
                proj.viewCount = 2;
                proj.views = proj_views;
                layers.push_back(reinterpret_cast<const XrCompositionLayerBaseHeader*>(&proj));
                submitted_kind = stereo_3d ? "StereoProjection" : "CinemaProjectionFallback";
                submitted_stereo = stereo_3d;

                if (stereo_3d && !hud_quad_rejected_ && hud_sc_.rendered_this_frame &&
                    hud_sc_.handle != XR_NULL_HANDLE && view_space_ != XR_NULL_HANDLE) {
                    // Premultiplied alpha (default when XR_COMPOSITION_LAYER_UNPREMULTIPLIED_ALPHA_BIT is unset).
                    hud_quad.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                    hud_quad.space = view_space_;
                    hud_quad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
                    hud_quad.subImage.swapchain = hud_sc_.handle;
                    hud_quad.subImage.imageRect = {{0, 0},
                                                   {static_cast<std::int32_t>(hud_sc_.width),
                                                    static_cast<std::int32_t>(hud_sc_.height)}};
                    hud_quad.subImage.imageArrayIndex = 0;
                    hud_quad.pose.orientation = {0.0f, 0.0f, 0.0f, 1.0f};
                    hud_quad.pose.position = {0.0f, kHudQuadYOffsetM, -kHudQuadDistanceM};
                    hud_quad.size = {kHudQuadWidthM, kHudQuadHeightM};
                    layers.push_back(reinterpret_cast<const XrCompositionLayerBaseHeader*>(&hud_quad));
                    submitted_kind = "StereoProjection+HudQuad";
                }
            } else if (cinema_sc_.rendered_this_frame) {
                const bool recenter_req = cinema_quad_recenter_requested_.exchange(false, std::memory_order_acq_rel);
                if (has_last_head_pose_ && (last_submitted_stereo_ || !cinema_quad_anchored_ || recenter_req)) {
                    anchor_cinema_quad_locked(last_head_pose_);
                }
                quad.layerFlags = 0;
                quad.space = local_space_;
                quad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
                quad.subImage.swapchain = cinema_sc_.handle;
                quad.subImage.imageRect = {{0, 0},
                                           {static_cast<std::int32_t>(cinema_sc_.width),
                                            static_cast<std::int32_t>(cinema_sc_.height)}};
                quad.subImage.imageArrayIndex = 0;
                if (cinema_quad_anchored_) {
                    quad.pose = to_xr_pose(cinema_quad_pose_);
                } else {
                    quad.pose.orientation = {0.0f, 0.0f, 0.0f, 1.0f};
                    quad.pose.position = {0.0f, 0.0f, -kCinemaQuadDistanceM};
                }
                quad.size = {kCinemaQuadWidthM, kCinemaQuadHeightM};
                layers.push_back(reinterpret_cast<const XrCompositionLayerBaseHeader*>(&quad));
                submitted_kind = "Cinema2DQuad";
            }
        }
        last_submitted_stereo_ = submitted_stereo;

        XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
        ei.displayTime = predicted_time_;
        ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
        ei.layerCount = static_cast<std::uint32_t>(layers.size());
        ei.layers = layers.empty() ? nullptr : layers.data();
        XrResult er = XR_SUCCESS;
        {
            std::lock_guard<std::mutex> qlk(vk::queue_mutex());
            er = xr::xrEndFrame(session_, &ei);
        }
        frame_begun_ = false;
        if (er != XR_SUCCESS) {
            if (end_err_logs_++ < 12)
                log("OpenXR: xrEndFrame(%s, layers=%u) -> %d", submitted_kind, ei.layerCount, static_cast<int>(er));
            if (stereo_3d && layers.size() > 1 && !hud_quad_rejected_ &&
                (er == XR_ERROR_LAYER_INVALID || er == XR_ERROR_LAYER_LIMIT_EXCEEDED ||
                 er == XR_ERROR_VALIDATION_FAILURE)) {
                hud_quad_rejected_ = true;
                log("OpenXR: Stereo HUD Quad layer rejected (%d); falling back to single-layer StereoProjection",
                    static_cast<int>(er));
            } else if (!stereo_3d && !quad_rejected_ && cinema_sc_.rendered_this_frame &&
                       (er == XR_ERROR_LAYER_INVALID || er == XR_ERROR_VALIDATION_FAILURE)) {
                quad_rejected_ = true;
                log("OpenXR: Cinema2D Quad layer rejected (%d); switching to StereoProjection fallback",
                    static_cast<int>(er));
            }
            return;
        }
        ++submitted_frames_;
        if (stereo_3d && layers.size() > 1 && !logged_first_hud_submit_) {
            logged_first_hud_submit_ = true;
            log("OpenXR: first floating VR HUD Quad submitted (dist=%.2fm, y=+%.2fm, size=%.2fx%.2fm, tex=%ux%u)",
                kHudQuadDistanceM, kHudQuadYOffsetM, kHudQuadWidthM, kHudQuadHeightM, hud_sc_.width, hud_sc_.height);
        }
        if (!logged_first_submit_ && !layers.empty()) {
            logged_first_submit_ = true;
            log("OpenXR: first frame submitted to HMD (%s, layers=%u)", submitted_kind, ei.layerCount);
        } else if (stereo_3d && !logged_first_stereo_submit_ && !layers.empty()) {
            logged_first_stereo_submit_ = true;
            const float dx = proj_views[1].pose.position.x - proj_views[0].pose.position.x;
            const float dy = proj_views[1].pose.position.y - proj_views[0].pose.position.y;
            const float dz = proj_views[1].pose.position.z - proj_views[0].pose.position.z;
            const float ipd_cm = std::sqrt(dx * dx + dy * dy + dz * dz) * 100.0f;
            constexpr float kRadToDeg = 57.2957795f;
            log("OpenXR: first StereoProjection submitted (IPD=%.2fcm, eye0_fov=[L=%.1f R=%.1f U=%.1f D=%.1f]deg, "
                "eye1_fov=[L=%.1f R=%.1f U=%.1f D=%.1f]deg, swapchain=%ux%u)",
                ipd_cm, proj_views[0].fov.angleLeft * kRadToDeg, proj_views[0].fov.angleRight * kRadToDeg,
                proj_views[0].fov.angleUp * kRadToDeg, proj_views[0].fov.angleDown * kRadToDeg,
                proj_views[1].fov.angleLeft * kRadToDeg, proj_views[1].fov.angleRight * kRadToDeg,
                proj_views[1].fov.angleUp * kRadToDeg, proj_views[1].fov.angleDown * kRadToDeg, eye_sc_[0].width,
                eye_sc_[0].height);
        } else if (submitted_frames_ % 300 == 0) {
            log("OpenXR: %llu frames submitted (%s, state=%s)",
                static_cast<unsigned long long>(submitted_frames_), submitted_kind,
                xr_session_state_name(session_state_));
        }
    }

    void install_vulkan_hooks() {
        vk_hooks_.extra_instance_extensions = [this]() -> std::vector<std::string> {
            if (has_vk_enable2_ || !xr::xrGetVulkanInstanceExtensionsKHR) return {};
            std::uint32_t cap = 0;
            xr::xrGetVulkanInstanceExtensionsKHR(instance_, system_, 0, &cap, nullptr);
            if (!cap) return {};
            std::vector<char> buf(cap);
            xr::xrGetVulkanInstanceExtensionsKHR(instance_, system_, cap, &cap, buf.data());
            return split_space_tokens(buf.data());
        };
        vk_hooks_.extra_device_extensions = [this]() -> std::vector<std::string> {
            if (has_vk_enable2_ || !xr::xrGetVulkanDeviceExtensionsKHR) return {};
            std::uint32_t cap = 0;
            xr::xrGetVulkanDeviceExtensionsKHR(instance_, system_, 0, &cap, nullptr);
            if (!cap) return {};
            std::vector<char> buf(cap);
            xr::xrGetVulkanDeviceExtensionsKHR(instance_, system_, cap, &cap, buf.data());
            return split_space_tokens(buf.data());
        };
        vk_hooks_.create_instance = [this](const VkInstanceCreateInfo* ici, VkInstance* out_inst,
                                           std::string& error) -> bool {
            if (has_vk_enable2_ && xr::xrCreateVulkanInstanceKHR) {
                XrVulkanInstanceCreateInfoKHR xvci{XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR};
                xvci.systemId = system_;
                xvci.pfnGetInstanceProcAddr = ::vkGetInstanceProcAddr;
                xvci.vulkanCreateInfo = ici;
                VkResult vr = VK_SUCCESS;
                const XrResult xr = xr::xrCreateVulkanInstanceKHR(instance_, &xvci, out_inst, &vr);
                if (XR_FAILED(xr) || vr != VK_SUCCESS) {
                    error = "xrCreateVulkanInstanceKHR failed (xr=" + std::to_string(static_cast<int>(xr)) +
                            ", vk=" + std::to_string(static_cast<int>(vr)) + ")";
                    return false;
                }
                return true;
            }
            if (::vkCreateInstance(ici, nullptr, out_inst) != VK_SUCCESS) {
                error = "vkCreateInstance failed";
                return false;
            }
            return true;
        };
        vk_hooks_.get_physical_device = [this](VkInstance vk_inst, VkPhysicalDevice* out_gpu,
                                               std::string& error) -> bool {
            if (has_vk_enable2_ && xr::xrGetVulkanGraphicsDevice2KHR) {
                XrVulkanGraphicsDeviceGetInfoKHR gi{XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR};
                gi.systemId = system_;
                gi.vulkanInstance = vk_inst;
                const XrResult xr = xr::xrGetVulkanGraphicsDevice2KHR(instance_, &gi, out_gpu);
                if (XR_FAILED(xr) || *out_gpu == VK_NULL_HANDLE) {
                    error = "xrGetVulkanGraphicsDevice2KHR failed (" + std::to_string(static_cast<int>(xr)) + ")";
                    return false;
                }
                return true;
            }
            if (xr::xrGetVulkanGraphicsDeviceKHR) {
                const XrResult xr = xr::xrGetVulkanGraphicsDeviceKHR(instance_, system_, vk_inst, out_gpu);
                if (XR_FAILED(xr) || *out_gpu == VK_NULL_HANDLE) {
                    error = "xrGetVulkanGraphicsDeviceKHR failed (" + std::to_string(static_cast<int>(xr)) + ")";
                    return false;
                }
                return true;
            }
            return true;
        };
        vk_hooks_.create_device = [this](VkPhysicalDevice gpu, const VkDeviceCreateInfo* dci, VkDevice* out_dev,
                                         std::string& error) -> bool {
            if (has_vk_enable2_ && xr::xrCreateVulkanDeviceKHR) {
                XrVulkanDeviceCreateInfoKHR xdci{XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR};
                xdci.systemId = system_;
                xdci.pfnGetInstanceProcAddr = ::vkGetInstanceProcAddr;
                xdci.vulkanPhysicalDevice = gpu;
                xdci.vulkanCreateInfo = dci;
                VkResult vr = VK_SUCCESS;
                const XrResult xr = xr::xrCreateVulkanDeviceKHR(instance_, &xdci, out_dev, &vr);
                if (XR_FAILED(xr) || vr != VK_SUCCESS) {
                    error = "xrCreateVulkanDeviceKHR failed (xr=" + std::to_string(static_cast<int>(xr)) +
                            ", vk=" + std::to_string(static_cast<int>(vr)) + ")";
                    return false;
                }
                return true;
            }
            if (::vkCreateDevice(gpu, dci, nullptr, out_dev) != VK_SUCCESS) {
                error = "vkCreateDevice failed";
                return false;
            }
            return true;
        };
        vk::set_external_vulkan_hooks(&vk_hooks_);
    }

    bool create_swapchains(std::uint32_t cinema_w, std::uint32_t cinema_h, std::string& error) {
        std::uint32_t nf = 0;
        const XrResult ef0 = xr::xrEnumerateSwapchainFormats(session_, 0, &nf, nullptr);
        if (ef0 != XR_SUCCESS) log("OpenXR: xrEnumerateSwapchainFormats(count) -> %d", static_cast<int>(ef0));
        std::vector<std::int64_t> fmts(nf);
        if (nf > 0) {
            xr::xrEnumerateSwapchainFormats(session_, nf, &nf, fmts.data());
            std::string fmt_list;
            for (std::uint32_t i = 0; i < nf && i < 16u; ++i) {
                if (i) fmt_list += ", ";
                fmt_list += std::to_string(fmts[i]);
            }
            log("OpenXR: runtime swapchain formats (%u): [%s]", nf, fmt_list.c_str());
        }

        const std::int64_t preferred[] = {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
                                          VK_FORMAT_B8G8R8A8_UNORM};
        std::int64_t chosen_fmt = fmts.empty() ? static_cast<std::int64_t>(VK_FORMAT_R8G8B8A8_SRGB) : fmts[0];
        bool matched = false;
        for (std::int64_t want : preferred) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(ctx_->physical, static_cast<VkFormat>(want), &fp);
            const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
            if ((fp.optimalTilingFeatures & need) != need) continue;
            for (std::int64_t avail : fmts) {
                if (avail == want) {
                    chosen_fmt = avail;
                    matched = true;
                    break;
                }
            }
            if (matched) break;
        }
        swapchain_format_ = chosen_fmt;

        auto make_sc = [&](std::uint32_t w, std::uint32_t h, XrSwapchainData& out) -> bool {
            XrSwapchainCreateInfo sci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
            sci.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
            sci.format = swapchain_format_;
            sci.sampleCount = 1;
            sci.width = std::max(1u, w);
            sci.height = std::max(1u, h);
            sci.faceCount = 1;
            sci.arraySize = 1;
            sci.mipCount = 1;
            const XrResult r = xr::xrCreateSwapchain(session_, &sci, &out.handle);
            if (XR_FAILED(r) || out.handle == XR_NULL_HANDLE) {
                error = "xrCreateSwapchain failed (" + std::to_string(static_cast<int>(r)) + ")";
                return false;
            }
            out.width = sci.width;
            out.height = sci.height;
            std::uint32_t ni = 0;
            xr::xrEnumerateSwapchainImages(out.handle, 0, &ni, nullptr);
            std::vector<XrSwapchainImageVulkan2KHR> imgs(ni, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR});
            xr::xrEnumerateSwapchainImages(out.handle, ni, &ni, reinterpret_cast<XrSwapchainImageBaseHeader*>(imgs.data()));
            out.images.resize(ni);
            out.views.assign(ni, VK_NULL_HANDLE);
            for (std::uint32_t i = 0; i < ni; ++i) {
                out.images[i] = imgs[i].image;
                VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                ivci.image = out.images[i];
                ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                ivci.format = static_cast<VkFormat>(swapchain_format_);
                ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                if (vkCreateImageView(ctx_->device, &ivci, nullptr, &out.views[i]) != VK_SUCCESS)
                    out.views[i] = VK_NULL_HANDLE;
            }
            return !out.images.empty();
        };

        for (int e = 0; e < 2; ++e)
            if (!make_sc(eye_w_[e], eye_h_[e], eye_sc_[e])) return false;
        const std::uint32_t quad_w = cinema_w ? cinema_w : 1280u;
        const std::uint32_t quad_h = cinema_h ? cinema_h : 720u;
        if (!make_sc(quad_w, quad_h, cinema_sc_)) return false;
        if (!make_sc(quad_w, quad_h, hud_sc_)) {
            log("OpenXR: optional HUD swapchain creation failed; continuing without floating HUD layer");
            hud_sc_ = {};
            hud_quad_rejected_ = true;
        }
        return true;
    }

    void create_blit_pipeline_locked() {
        if (!ctx_ || !ctx_->device) return;
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(ctx_->device, &sci, nullptr, &blit_sampler_) != VK_SUCCESS) return;

        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dsli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dsli.bindingCount = 1;
        dsli.pBindings = &binding;
        if (vkCreateDescriptorSetLayout(ctx_->device, &dsli, nullptr, &blit_dsl_) != VK_SUCCESS) return;

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(VrBlitPushConstants);
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &blit_dsl_;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(ctx_->device, &pli, nullptr, &blit_pipe_layout_) != VK_SUCCESS) return;

        VkDescriptorPoolSize pool_sz{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kBlitSlots};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = kBlitSlots;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &pool_sz;
        if (vkCreateDescriptorPool(ctx_->device, &dpi, nullptr, &blit_desc_pool_) != VK_SUCCESS) return;

        VkDescriptorSetLayout dsls[kBlitSlots];
        for (std::uint32_t i = 0; i < kBlitSlots; ++i) dsls[i] = blit_dsl_;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = blit_desc_pool_;
        dsai.descriptorSetCount = kBlitSlots;
        dsai.pSetLayouts = dsls;
        if (vkAllocateDescriptorSets(ctx_->device, &dsai, blit_ds_) != VK_SUCCESS) return;

        auto make_shader = [&](const std::uint32_t* words, std::size_t count) -> VkShaderModule {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = count * sizeof(std::uint32_t);
            smci.pCode = words;
            VkShaderModule mod = VK_NULL_HANDLE;
            if (vkCreateShaderModule(ctx_->device, &smci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
            return mod;
        };
        const VkShaderModule vs = make_shader(vk::kPresentVertSpv, vk::kPresentVertSpvCount);
        const VkShaderModule fs = make_shader(vk::kPresentVrBlitFragSpv, vk::kPresentVrBlitFragSpvCount);
        const VkShaderModule fs_fxaa = make_shader(vk::kPresentVrFxaaBlitFragSpv, vk::kPresentVrFxaaBlitFragSpvCount);
        const VkShaderModule fs_hud = make_shader(vk::kPresentHudBlitFragSpv, vk::kPresentHudBlitFragSpvCount);
        if (vs && fs) {
            VkPipelineShaderStageCreateInfo stages[2]{
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr},
            };
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vp.viewportCount = 1;
            vp.scissorCount = 1;
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = VK_POLYGON_MODE_FILL;
            rs.cullMode = VK_CULL_MODE_NONE;
            rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
            rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkPipelineColorBlendAttachmentState cba{};
            cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                                 VK_COLOR_COMPONENT_A_BIT;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = 1;
            cb.pAttachments = &cba;
            const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dyn.dynamicStateCount = 2;
            dyn.pDynamicStates = dyn_states;
            const VkFormat color_fmt = static_cast<VkFormat>(swapchain_format_);
            VkPipelineRenderingCreateInfo rend{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            rend.colorAttachmentCount = 1;
            rend.pColorAttachmentFormats = &color_fmt;
            VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gp.pNext = &rend;
            gp.stageCount = 2;
            gp.pStages = stages;
            gp.pVertexInputState = &vi;
            gp.pInputAssemblyState = &ia;
            gp.pViewportState = &vp;
            gp.pRasterizationState = &rs;
            gp.pMultisampleState = &ms;
            gp.pColorBlendState = &cb;
            gp.pDynamicState = &dyn;
            gp.layout = blit_pipe_layout_;
            if (vkCreateGraphicsPipelines(ctx_->device, ctx_->pipeline_cache, 1, &gp, nullptr, &blit_pipe_) != VK_SUCCESS)
                blit_pipe_ = VK_NULL_HANDLE;
            if (fs_fxaa) {
                stages[1].module = fs_fxaa;
                if (vkCreateGraphicsPipelines(ctx_->device, ctx_->pipeline_cache, 1, &gp, nullptr, &blit_fxaa_pipe_) !=
                    VK_SUCCESS)
                    blit_fxaa_pipe_ = VK_NULL_HANDLE;
            }
            if (fs_hud) {
                stages[1].module = fs_hud;
                if (vkCreateGraphicsPipelines(ctx_->device, ctx_->pipeline_cache, 1, &gp, nullptr, &hud_blit_pipe_) !=
                    VK_SUCCESS)
                    hud_blit_pipe_ = VK_NULL_HANDLE;
            }
        }
        if (vs) vkDestroyShaderModule(ctx_->device, vs, nullptr);
        if (fs) vkDestroyShaderModule(ctx_->device, fs, nullptr);
        if (fs_fxaa) vkDestroyShaderModule(ctx_->device, fs_fxaa, nullptr);
        if (fs_hud) vkDestroyShaderModule(ctx_->device, fs_hud, nullptr);
    }

    bool create_actions(std::string& error) {
        if (!xr::xrCreateActionSet || !xr::xrCreateAction || !xr::xrStringToPath ||
            !xr::xrSuggestInteractionProfileBindings || !xr::xrAttachSessionActionSets) {
            log("OpenXR: action functions missing; skipping controller actions");
            return true;
        }
        XrActionSetCreateInfo asci{XR_TYPE_ACTION_SET_CREATE_INFO};
        std::strncpy(asci.actionSetName, "arms_gameplay", XR_MAX_ACTION_SET_NAME_SIZE - 1);
        std::strncpy(asci.localizedActionSetName, "ARMS Gameplay", XR_MAX_LOCALIZED_ACTION_SET_NAME_SIZE - 1);
        asci.priority = 0;
        const XrResult asr = xr::xrCreateActionSet(instance_, &asci, &action_set_);
        if (XR_FAILED(asr)) {
            error = "xrCreateActionSet failed (" + std::to_string(static_cast<int>(asr)) + ")";
            return false;
        }

        xr::xrStringToPath(instance_, "/user/hand/left", &hand_paths_[0]);
        xr::xrStringToPath(instance_, "/user/hand/right", &hand_paths_[1]);

        auto mk_act = [&](XrActionType type, const char* id, const char* loc, bool both_hands, XrAction& out) {
            XrActionCreateInfo aci{XR_TYPE_ACTION_CREATE_INFO};
            aci.actionType = type;
            std::strncpy(aci.actionName, id, XR_MAX_ACTION_NAME_SIZE - 1);
            std::strncpy(aci.localizedActionName, loc, XR_MAX_LOCALIZED_ACTION_NAME_SIZE - 1);
            if (both_hands) {
                aci.countSubactionPaths = 2;
                aci.subactionPaths = hand_paths_;
            }
            const XrResult ar = xr::xrCreateAction(action_set_, &aci, &out);
            if (ar != XR_SUCCESS) log("OpenXR: xrCreateAction('%s') -> %d", id, static_cast<int>(ar));
        };

        mk_act(XR_ACTION_TYPE_POSE_INPUT, "grip_pose", "Hand Grip Pose", true, act_pose_);
        mk_act(XR_ACTION_TYPE_VECTOR2F_INPUT, "thumbstick", "Thumbstick", true, act_thumb_);
        mk_act(XR_ACTION_TYPE_FLOAT_INPUT, "trigger", "Trigger", true, act_trigger_);
        mk_act(XR_ACTION_TYPE_FLOAT_INPUT, "grip", "Grip", true, act_grip_);
        mk_act(XR_ACTION_TYPE_BOOLEAN_INPUT, "thumb_click", "Thumbstick Click", true, act_thumb_click_);
        mk_act(XR_ACTION_TYPE_BOOLEAN_INPUT, "btn_a", "Button A", false, act_a_);
        mk_act(XR_ACTION_TYPE_BOOLEAN_INPUT, "btn_b", "Button B", false, act_b_);
        mk_act(XR_ACTION_TYPE_BOOLEAN_INPUT, "btn_x", "Button X", false, act_x_);
        mk_act(XR_ACTION_TYPE_BOOLEAN_INPUT, "btn_y", "Button Y", false, act_y_);
        mk_act(XR_ACTION_TYPE_BOOLEAN_INPUT, "btn_menu", "Menu Button", false, act_menu_);

        for (int h = 0; h < 2; ++h) {
            if (act_pose_ != XR_NULL_HANDLE && xr::xrCreateActionSpace) {
                XrActionSpaceCreateInfo spci{XR_TYPE_ACTION_SPACE_CREATE_INFO};
                spci.action = act_pose_;
                spci.subactionPath = hand_paths_[h];
                spci.poseInActionSpace.orientation = {0, 0, 0, 1};
                const XrResult r = xr::xrCreateActionSpace(session_, &spci, &hand_spaces_[h]);
                if (r != XR_SUCCESS) log("OpenXR: xrCreateActionSpace(%d) -> %d", h, static_cast<int>(r));
            }
        }

        auto path = [&](const char* s) -> XrPath {
            XrPath p = XR_NULL_PATH;
            const XrResult r = xr::xrStringToPath(instance_, s, &p);
            if (r != XR_SUCCESS) log("OpenXR: xrStringToPath('%s') -> %d", s, static_cast<int>(r));
            return p;
        };
        auto add_bind = [&](std::vector<XrActionSuggestedBinding>& dst, XrAction a, const char* pstr) {
            if (a == XR_NULL_HANDLE) return;
            const XrPath p = path(pstr);
            if (p != XR_NULL_PATH) dst.push_back({a, p});
        };

        // Meta Quest 3 Touch interaction profile (strictly valid OpenXR 1.0 paths; no reserved system/click).
        std::vector<XrActionSuggestedBinding> touch_bindings;
        add_bind(touch_bindings, act_pose_, "/user/hand/left/input/grip/pose");
        add_bind(touch_bindings, act_pose_, "/user/hand/right/input/grip/pose");
        add_bind(touch_bindings, act_thumb_, "/user/hand/left/input/thumbstick");
        add_bind(touch_bindings, act_thumb_, "/user/hand/right/input/thumbstick");
        add_bind(touch_bindings, act_trigger_, "/user/hand/left/input/trigger/value");
        add_bind(touch_bindings, act_trigger_, "/user/hand/right/input/trigger/value");
        add_bind(touch_bindings, act_grip_, "/user/hand/left/input/squeeze/value");
        add_bind(touch_bindings, act_grip_, "/user/hand/right/input/squeeze/value");
        add_bind(touch_bindings, act_thumb_click_, "/user/hand/left/input/thumbstick/click");
        add_bind(touch_bindings, act_thumb_click_, "/user/hand/right/input/thumbstick/click");
        add_bind(touch_bindings, act_a_, "/user/hand/right/input/a/click");
        add_bind(touch_bindings, act_b_, "/user/hand/right/input/b/click");
        add_bind(touch_bindings, act_x_, "/user/hand/left/input/x/click");
        add_bind(touch_bindings, act_y_, "/user/hand/left/input/y/click");
        add_bind(touch_bindings, act_menu_, "/user/hand/left/input/menu/click");

        XrInteractionProfileSuggestedBinding touch_sb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        touch_sb.interactionProfile = path("/interaction_profiles/oculus/touch_controller");
        touch_sb.countSuggestedBindings = static_cast<std::uint32_t>(touch_bindings.size());
        touch_sb.suggestedBindings = touch_bindings.data();
        const XrResult tr = xr::xrSuggestInteractionProfileBindings(instance_, &touch_sb);
        log("OpenXR: suggest bindings (/interaction_profiles/oculus/touch_controller, %u bindings) -> %d",
            touch_sb.countSuggestedBindings, static_cast<int>(tr));

        // Universal fallback profile (valid KHR simple_controller paths only).
        std::vector<XrActionSuggestedBinding> simple_bindings;
        add_bind(simple_bindings, act_pose_, "/user/hand/left/input/grip/pose");
        add_bind(simple_bindings, act_pose_, "/user/hand/right/input/grip/pose");
        add_bind(simple_bindings, act_menu_, "/user/hand/left/input/menu/click");
        XrInteractionProfileSuggestedBinding simple_sb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        simple_sb.interactionProfile = path("/interaction_profiles/khr/simple_controller");
        simple_sb.countSuggestedBindings = static_cast<std::uint32_t>(simple_bindings.size());
        simple_sb.suggestedBindings = simple_bindings.data();
        const XrResult sr = xr::xrSuggestInteractionProfileBindings(instance_, &simple_sb);
        if (sr != XR_SUCCESS) {
            log("OpenXR: suggest bindings (khr/simple_controller) -> %d", static_cast<int>(sr));
        }

        XrSessionActionSetsAttachInfo asai{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
        asai.countActionSets = 1;
        asai.actionSets = &action_set_;
        const XrResult ar = xr::xrAttachSessionActionSets(session_, &asai);
        log("OpenXR: xrAttachSessionActionSets -> %d", static_cast<int>(ar));
        return true;
    }

    void log_active_interaction_profiles_locked() {
        if (!xr::xrGetCurrentInteractionProfile || !xr::xrPathToString || session_ == XR_NULL_HANDLE) return;
        for (int h = 0; h < 2; ++h) {
            XrInteractionProfileState st{XR_TYPE_INTERACTION_PROFILE_STATE};
            const XrResult r = xr::xrGetCurrentInteractionProfile(session_, hand_paths_[h], &st);
            if (r != XR_SUCCESS) {
                log("OpenXR: hand[%d] active profile query -> %d", h, static_cast<int>(r));
                continue;
            }
            if (st.interactionProfile == XR_NULL_PATH) {
                log("OpenXR: hand[%d] active profile = <none>", h);
                continue;
            }
            char buf[256]{};
            std::uint32_t len = 0;
            if (xr::xrPathToString(instance_, st.interactionProfile, sizeof(buf), &len, buf) == XR_SUCCESS)
                log("OpenXR: hand[%d] active profile = %s", h, buf);
        }
    }

    void poll_events_locked() {
        XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
        for (;;) {
            const XrResult pr = xr::xrPollEvent(instance_, &ev);
            if (pr == XR_EVENT_UNAVAILABLE) break;
            if (pr != XR_SUCCESS) {
                if (poll_err_logs_++ < 10) log("OpenXR: xrPollEvent -> %d", static_cast<int>(pr));
                break;
            }
            if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                const auto* sc = reinterpret_cast<const XrEventDataSessionStateChanged*>(&ev);
                const XrSessionState prev = session_state_;
                session_state_ = sc->state;
                log("OpenXR: XrSessionState %s (%d) -> %s (%d)", xr_session_state_name(prev), static_cast<int>(prev),
                    xr_session_state_name(session_state_), static_cast<int>(session_state_));
                switch (sc->state) {
                    case XR_SESSION_STATE_READY: {
                        XrSessionBeginInfo sbi{XR_TYPE_SESSION_BEGIN_INFO};
                        sbi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                        const XrResult bsr = xr::xrBeginSession(session_, &sbi);
                        if (bsr == XR_SUCCESS) {
                            session_running_ = true;
                            log("OpenXR: xrBeginSession succeeded (session RUNNING)");
                        } else {
                            log("OpenXR: xrBeginSession failed -> %d", static_cast<int>(bsr));
                        }
                        break;
                    }
                    case XR_SESSION_STATE_FOCUSED:
                        log_active_interaction_profiles_locked();
                        if (!cinema_anchored_while_focused_) {
                            focused_frames_ = 0;
                            cinema_startup_jump_recentered_ = false;
                            cinema_quad_recenter_requested_.store(true, std::memory_order_release);
                        }
                        break;
                    case XR_SESSION_STATE_STOPPING: {
                        const XrResult esr = xr::xrEndSession(session_);
                        log("OpenXR: xrEndSession -> %d", static_cast<int>(esr));
                        session_running_ = false;
                        break;
                    }
                    case XR_SESSION_STATE_EXITING:
                    case XR_SESSION_STATE_LOSS_PENDING:
                        session_running_ = false;
                        exit_requested_.store(true, std::memory_order_release);
                        break;
                    default: break;
                }
            } else if (ev.type == XR_TYPE_EVENT_DATA_INTERACTION_PROFILE_CHANGED) {
                log("OpenXR: interaction profile changed");
                log_active_interaction_profiles_locked();
            } else if (ev.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
                log("OpenXR: instance loss pending");
                exit_requested_.store(true, std::memory_order_release);
            }
            ev = {XR_TYPE_EVENT_DATA_BUFFER};
        }
    }

    void poll_actions_locked(XrFrame& out) {
        if (action_set_ == XR_NULL_HANDLE || session_state_ != XR_SESSION_STATE_FOCUSED || !xr::xrSyncActions) {
            out.hand[0] = {};
            out.hand[1] = {};
            return;
        }
        XrActiveActionSet aas{action_set_, XR_NULL_PATH};
        XrActionsSyncInfo asi{XR_TYPE_ACTIONS_SYNC_INFO};
        asi.countActiveActionSets = 1;
        asi.activeActionSets = &aas;
        const XrResult sr = xr::xrSyncActions(session_, &asi);
        if (sr != XR_SUCCESS) {
            if (sr != XR_SESSION_NOT_FOCUSED && sync_err_logs_++ < 10)
                log("OpenXR: xrSyncActions -> %d", static_cast<int>(sr));
            return;
        }
        if (!logged_first_sync_) {
            logged_first_sync_ = true;
            log("OpenXR: xrSyncActions active (FOCUSED)");
            log_active_interaction_profiles_locked();
        }

        auto read_bool = [&](XrAction a, XrPath sub) -> bool {
            if (!a || !xr::xrGetActionStateBoolean) return false;
            XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
            gi.action = a;
            gi.subactionPath = sub;
            XrActionStateBoolean st{XR_TYPE_ACTION_STATE_BOOLEAN};
            return XR_SUCCEEDED(xr::xrGetActionStateBoolean(session_, &gi, &st)) && st.isActive && st.currentState;
        };
        auto read_float = [&](XrAction a, XrPath sub) -> float {
            if (!a || !xr::xrGetActionStateFloat) return 0.0f;
            XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
            gi.action = a;
            gi.subactionPath = sub;
            XrActionStateFloat st{XR_TYPE_ACTION_STATE_FLOAT};
            return (XR_SUCCEEDED(xr::xrGetActionStateFloat(session_, &gi, &st)) && st.isActive) ? st.currentState : 0.0f;
        };
        auto read_vec2 = [&](XrAction a, XrPath sub, float (&dst)[2]) {
            dst[0] = dst[1] = 0.0f;
            if (!a || !xr::xrGetActionStateVector2f) return;
            XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
            gi.action = a;
            gi.subactionPath = sub;
            XrActionStateVector2f st{XR_TYPE_ACTION_STATE_VECTOR2F};
            if (XR_SUCCEEDED(xr::xrGetActionStateVector2f(session_, &gi, &st)) && st.isActive) {
                dst[0] = st.currentState.x;
                dst[1] = st.currentState.y;
            }
        };

        const bool btn_a = read_bool(act_a_, XR_NULL_PATH);
        const bool btn_b = read_bool(act_b_, XR_NULL_PATH);
        const bool btn_x = read_bool(act_x_, XR_NULL_PATH);
        const bool btn_y = read_bool(act_y_, XR_NULL_PATH);
        const bool btn_menu = read_bool(act_menu_, XR_NULL_PATH);

        for (int h = 0; h < 2; ++h) {
            ControllerState& cs = out.hand[h];
            cs = {};
            if (hand_spaces_[h] != XR_NULL_HANDLE) {
                XrSpaceVelocity vel{XR_TYPE_SPACE_VELOCITY};
                XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
                loc.next = &vel;
                if (XR_SUCCEEDED(xr::xrLocateSpace(hand_spaces_[h], local_space_, predicted_time_, &loc))) {
                    const bool pos_ok = (loc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) != 0;
                    const bool ori_ok = (loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) != 0;
                    cs.valid = pos_ok && ori_ok;
                    if (cs.valid) {
                        cs.pose = to_arms_pose(loc.pose);
                        const bool lv = (vel.velocityFlags & XR_SPACE_VELOCITY_LINEAR_VALID_BIT) != 0;
                        const bool av = (vel.velocityFlags & XR_SPACE_VELOCITY_ANGULAR_VALID_BIT) != 0;
                        cs.velocity_valid = lv;
                        if (lv) cs.linear_velocity = {vel.linearVelocity.x, vel.linearVelocity.y, vel.linearVelocity.z};
                        if (av) cs.angular_velocity = {vel.angularVelocity.x, vel.angularVelocity.y, vel.angularVelocity.z};
                    }
                }
            }
            read_vec2(act_thumb_, hand_paths_[h], cs.thumb);
            cs.trigger = read_float(act_trigger_, hand_paths_[h]);
            cs.grip = read_float(act_grip_, hand_paths_[h]);
            cs.btn_thumb = read_bool(act_thumb_click_, hand_paths_[h]);
            if (h == 0) {
                cs.btn_primary = btn_x;
                cs.btn_secondary = btn_y;
                cs.btn_menu = btn_menu;
            } else {
                cs.btn_primary = btn_a;
                cs.btn_secondary = btn_b;
            }
        }

        if (!logged_first_touch_input_) {
            const bool any_btn = btn_a || btn_b || btn_x || btn_y || btn_menu || out.hand[0].trigger > 0.3f ||
                                 out.hand[1].trigger > 0.3f || out.hand[0].grip > 0.3f || out.hand[1].grip > 0.3f ||
                                 std::fabs(out.hand[0].thumb[0]) > 0.25f || std::fabs(out.hand[0].thumb[1]) > 0.25f;
            if (any_btn) {
                logged_first_touch_input_ = true;
                log("OpenXR: Touch input detected (A=%d B=%d X=%d Y=%d Menu=%d Ltrig=%.2f Rtrig=%.2f Lgrip=%.2f Rgrip=%.2f Lstick=(%.2f,%.2f))",
                    btn_a, btn_b, btn_x, btn_y, btn_menu, out.hand[0].trigger, out.hand[1].trigger,
                    out.hand[0].grip, out.hand[1].grip, out.hand[0].thumb[0], out.hand[0].thumb[1]);
            }
        }
    }

    bool blit_into_swapchain_locked(XrSwapchainData& sc, const char* label, bool& logged_first, VkImage src,
                                    VkExtent2D src_size, VkRect2D crop, VkImageLayout src_layout,
                                    VkImageView src_view, float gamma_power, bool is_hud = false,
                                    bool fxaa_enable = false, float sharpen_amount = 0.0f) {
        const std::uint32_t slot = blit_slot_;
        const VkCommandBuffer blit_cb = blit_cb_[slot];
        const VkFence blit_fence = blit_fence_[slot];
        const VkDescriptorSet blit_ds = blit_ds_[slot];
        if (!ctx_ || !blit_cb || !blit_fence || sc.handle == XR_NULL_HANDLE || sc.images.empty()) return false;
        std::uint32_t img_idx = 0;
        XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
        const XrResult ar = xr::xrAcquireSwapchainImage(sc.handle, &ai, &img_idx);
        if (ar != XR_SUCCESS || img_idx >= sc.images.size()) {
            if (blit_err_logs_++ < 10) log("OpenXR: xrAcquireSwapchainImage -> %d (idx=%u)", static_cast<int>(ar), img_idx);
            return false;
        }

        XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
        wi.timeout = XR_INFINITE_DURATION;
        const XrResult wr = xr::xrWaitSwapchainImage(sc.handle, &wi);
        if (wr != XR_SUCCESS) {
            if (blit_err_logs_++ < 10) log("OpenXR: xrWaitSwapchainImage -> %d", static_cast<int>(wr));
            XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
            xr::xrReleaseSwapchainImage(sc.handle, &ri);
            return false;
        }

        if (blit_fence_pending_[slot]) {
            if (vkWaitForFences(ctx_->device, 1, &blit_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
                XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
                xr::xrReleaseSwapchainImage(sc.handle, &ri);
                return false;
            }
            blit_fence_pending_[slot] = false;
        }
        blit_slot_ = (slot + 1u) % kBlitSlots;

        const std::int32_t sw = static_cast<std::int32_t>(src_size.width);
        const std::int32_t sh = static_cast<std::int32_t>(src_size.height);
        std::int32_t cx = std::clamp<std::int32_t>(crop.offset.x, 0, sw);
        std::int32_t cy = std::clamp<std::int32_t>(crop.offset.y, 0, sh);
        std::int32_t cw = std::clamp<std::int32_t>(static_cast<std::int32_t>(crop.extent.width), 0, sw - cx);
        std::int32_t ch = std::clamp<std::int32_t>(static_cast<std::int32_t>(crop.extent.height), 0, sh - cy);
        if (cw <= 0 || ch <= 0) cx = 0, cy = 0, cw = sw, ch = sh;

        const VkImage dst = sc.images[img_idx];
        const VkImageView dst_view = (img_idx < sc.views.size()) ? sc.views[img_idx] : VK_NULL_HANDLE;
        const bool use_aa_pipe = (!is_hud && (fxaa_enable || sharpen_amount > 0.005f) && blit_fxaa_pipe_ != VK_NULL_HANDLE);
        const VkPipeline active_pipe = (is_hud && hud_blit_pipe_ != VK_NULL_HANDLE) ? hud_blit_pipe_
                                     : use_aa_pipe                                  ? blit_fxaa_pipe_
                                                                                    : blit_pipe_;
        const bool use_shader_blit =
            (src_view != VK_NULL_HANDLE && dst_view != VK_NULL_HANDLE && active_pipe != VK_NULL_HANDLE &&
             blit_ds != VK_NULL_HANDLE && blit_sampler_ != VK_NULL_HANDLE);
        const float srgb_decode = is_srgb_vk_format(swapchain_format_) ? 1.0f : 0.0f;

        if (!logged_first) {
            logged_first = true;
            log("OpenXR: first blit (%s): shader_blit=%d fxaa=%d sharp=%.2f srgb_decode=%.1f gamma=%.2f src=%dx%d crop=(%d,%d %dx%d) "
                "dst=%ux%u fmt=%s src_view=%d dst_view=%d",
                label, use_shader_blit ? 1 : 0, (use_aa_pipe && fxaa_enable) ? 1 : 0,
                use_aa_pipe ? sharpen_amount : 0.0f, srgb_decode, gamma_power, sw, sh, cx, cy, cw, ch, sc.width,
                sc.height, vk_format_name(swapchain_format_), src_view != VK_NULL_HANDLE ? 1 : 0,
                dst_view != VK_NULL_HANDLE ? 1 : 0);
        }

        if (use_shader_blit) {
            VkDescriptorImageInfo dii{};
            dii.sampler = blit_sampler_;
            dii.imageView = src_view;
            dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wds.dstSet = blit_ds;
            wds.dstBinding = 0;
            wds.descriptorCount = 1;
            wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            wds.pImageInfo = &dii;
            vkUpdateDescriptorSets(ctx_->device, 1, &wds, 0, nullptr);
        }

        vkResetCommandBuffer(blit_cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        bool ok = (vkBeginCommandBuffer(blit_cb, &bi) == VK_SUCCESS);
        if (ok) {
            if (use_shader_blit) {
                // ARMS NVN window textures hold already-sRGB-encoded bytes in a UNORM texture.
                // Sampling via UNORM src_view and decoding sRGB->linear in the shader avoids the
                // double-gamma washout that vkCmdBlitImage(UNORM -> SRGB) introduces.
                cmd_barrier_image(blit_cb, src, src_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                cmd_barrier_image(blit_cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);

                VkRenderingAttachmentInfo color_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                color_att.imageView = dst_view;
                color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                ri.renderArea = {{0, 0}, {sc.width, sc.height}};
                ri.layerCount = 1;
                ri.colorAttachmentCount = 1;
                ri.pColorAttachments = &color_att;
                vkCmdBeginRendering(blit_cb, &ri);

                VkViewport vp{0.0f, 0.0f, static_cast<float>(sc.width), static_cast<float>(sc.height), 0.0f, 1.0f};
                VkRect2D scissor{{0, 0}, {sc.width, sc.height}};
                vkCmdSetViewport(blit_cb, 0, 1, &vp);
                vkCmdSetScissor(blit_cb, 0, 1, &scissor);
                vkCmdBindPipeline(blit_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, active_pipe);
                vkCmdBindDescriptorSets(blit_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, blit_pipe_layout_, 0, 1, &blit_ds,
                                        0, nullptr);
                const VrBlitPushConstants pc{
                    static_cast<float>(std::max(1, sw)),
                    static_cast<float>(std::max(1, sh)),
                    static_cast<float>(cx),
                    static_cast<float>(cy),
                    static_cast<float>(std::max(1, cw)),
                    static_cast<float>(std::max(1, ch)),
                    srgb_decode,
                    gamma_power,
                    fxaa_enable ? 1.0f : 0.0f,
                    sharpen_amount,
                };
                vkCmdPushConstants(blit_cb, blit_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdDraw(blit_cb, 3, 1, 0, 0);
                vkCmdEndRendering(blit_cb);

                cmd_barrier_image(blit_cb, src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, src_layout,
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
                cmd_barrier_image(blit_cb, dst, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                  VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
            } else {
                cmd_barrier_image(blit_cb, src, src_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                cmd_barrier_image(blit_cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  VK_ACCESS_TRANSFER_WRITE_BIT);

                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.srcOffsets[0] = {cx, cy, 0};
                blit.srcOffsets[1] = {cx + cw, cy + ch, 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.dstOffsets[0] = {0, 0, 0};
                blit.dstOffsets[1] = {static_cast<std::int32_t>(sc.width), static_cast<std::int32_t>(sc.height), 1};
                ::vkCmdBlitImage(blit_cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

                cmd_barrier_image(blit_cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src_layout,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
                cmd_barrier_image(blit_cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            }
            ok = (vkEndCommandBuffer(blit_cb) == VK_SUCCESS);
        }
        if (ok) {
            vkResetFences(ctx_->device, 1, &blit_fence);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &blit_cb;
            {
                std::lock_guard<std::mutex> qlk(vk::queue_mutex());
                ok = (vkQueueSubmit(ctx_->queue, 1, &si, blit_fence) == VK_SUCCESS);
            }
            if (ok) {
                blit_fence_pending_[slot] = true;
                static const bool sync_blit = [] {
                    const char* v = std::getenv("ARMSVR_XR_SYNC_BLIT");
                    return v && v[0] == '1';
                }();
                if (sync_blit) {
                    ok = (vkWaitForFences(ctx_->device, 1, &blit_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
                    blit_fence_pending_[slot] = false;
                }
            }
        }

        XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        const XrResult rr = xr::xrReleaseSwapchainImage(sc.handle, &ri);
        if (rr != XR_SUCCESS && blit_err_logs_++ < 10) {
            log("OpenXR: xrReleaseSwapchainImage -> %d", static_cast<int>(rr));
        }
        if (ok && rr == XR_SUCCESS) sc.rendered_this_frame = true;
        return ok && rr == XR_SUCCESS;
    }

    void destroy_session_objects_locked() {
        std::lock_guard<std::mutex> qlk(vk::queue_mutex());
        if (ctx_ && ctx_->device) {
            vkDeviceWaitIdle(ctx_->device);
        }
        for (XrSpace& s : hand_spaces_) {
            if (s != XR_NULL_HANDLE && xr::xrDestroySpace) xr::xrDestroySpace(s);
            s = XR_NULL_HANDLE;
        }
        if (action_set_ != XR_NULL_HANDLE && xr::xrDestroyActionSet) {
            xr::xrDestroyActionSet(action_set_);
            action_set_ = XR_NULL_HANDLE;
        }
        for (auto* sc : {&eye_sc_[0], &eye_sc_[1], &cinema_sc_, &hud_sc_}) {
            if (ctx_ && ctx_->device) {
                for (VkImageView v : sc->views) {
                    if (v) vkDestroyImageView(ctx_->device, v, nullptr);
                }
            }
            if (sc->handle != XR_NULL_HANDLE && xr::xrDestroySwapchain) xr::xrDestroySwapchain(sc->handle);
            *sc = {};
        }
        for (XrSpace* sp : {&local_space_, &view_space_}) {
            if (*sp != XR_NULL_HANDLE && xr::xrDestroySpace) xr::xrDestroySpace(*sp);
            *sp = XR_NULL_HANDLE;
        }
        if (session_ != XR_NULL_HANDLE && xr::xrDestroySession) {
            xr::xrDestroySession(session_);
            session_ = XR_NULL_HANDLE;
        }
        if (ctx_ && ctx_->device) {
            if (hud_blit_pipe_) vkDestroyPipeline(ctx_->device, hud_blit_pipe_, nullptr);
            if (blit_fxaa_pipe_) vkDestroyPipeline(ctx_->device, blit_fxaa_pipe_, nullptr);
            if (blit_pipe_) vkDestroyPipeline(ctx_->device, blit_pipe_, nullptr);
            if (blit_desc_pool_) vkDestroyDescriptorPool(ctx_->device, blit_desc_pool_, nullptr);
            if (blit_pipe_layout_) vkDestroyPipelineLayout(ctx_->device, blit_pipe_layout_, nullptr);
            if (blit_dsl_) vkDestroyDescriptorSetLayout(ctx_->device, blit_dsl_, nullptr);
            if (blit_sampler_) vkDestroySampler(ctx_->device, blit_sampler_, nullptr);
            for (std::uint32_t i = 0; i < kBlitSlots; ++i) {
                if (blit_fence_[i]) vkDestroyFence(ctx_->device, blit_fence_[i], nullptr);
            }
            if (blit_pool_) vkDestroyCommandPool(ctx_->device, blit_pool_, nullptr);
        }
        hud_blit_pipe_ = VK_NULL_HANDLE;
        blit_fxaa_pipe_ = VK_NULL_HANDLE;
        blit_pipe_ = VK_NULL_HANDLE;
        blit_desc_pool_ = VK_NULL_HANDLE;
        blit_pipe_layout_ = VK_NULL_HANDLE;
        blit_dsl_ = VK_NULL_HANDLE;
        blit_sampler_ = VK_NULL_HANDLE;
        for (std::uint32_t i = 0; i < kBlitSlots; ++i) {
            blit_ds_[i] = VK_NULL_HANDLE;
            blit_fence_[i] = VK_NULL_HANDLE;
            blit_cb_[i] = VK_NULL_HANDLE;
            blit_fence_pending_[i] = false;
        }
        blit_slot_ = 0;
        blit_pool_ = VK_NULL_HANDLE;
        session_running_ = false;
        frame_begun_ = false;
        cinema_quad_anchored_ = false;
        cinema_anchored_while_focused_ = false;
        cinema_startup_jump_recentered_ = false;
        cinema_anchored_head_y_ = 0.0f;
        focused_frames_ = 0;
        has_last_head_pose_ = false;
        last_submitted_stereo_ = false;
        cinema_quad_recenter_requested_.store(true, std::memory_order_relaxed);
    }

    mutable std::mutex mu_;
    std::atomic<bool> shutting_down_{false};
    std::atomic<bool> exit_requested_{false};

    std::string runtime_name_;
    std::string system_name_;
    bool has_vk_enable2_ = false;
    bool has_vk_enable1_ = false;
    vk::ExternalVulkanHooks vk_hooks_{};

    XrInstance instance_ = XR_NULL_HANDLE;
    XrSystemId system_ = XR_NULL_SYSTEM_ID;
    XrViewConfigurationView view_cfg_[2] = {{XR_TYPE_VIEW_CONFIGURATION_VIEW}, {XR_TYPE_VIEW_CONFIGURATION_VIEW}};
    std::uint32_t eye_w_[2] = {0, 0};
    std::uint32_t eye_h_[2] = {0, 0};

    // 12 async blit slots = 4 complete stereo VR frames (eye0 + hud + eye1) without stalling on blit fences.
    static constexpr std::uint32_t kBlitSlots = 12;
    vk::Context* ctx_ = nullptr;
    VkCommandPool blit_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer blit_cb_[kBlitSlots]{};
    VkFence blit_fence_[kBlitSlots]{};
    bool blit_fence_pending_[kBlitSlots]{};
    std::uint32_t blit_slot_ = 0;
    VkSampler blit_sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout blit_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout blit_pipe_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool blit_desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet blit_ds_[kBlitSlots]{};
    VkPipeline blit_pipe_ = VK_NULL_HANDLE;
    VkPipeline blit_fxaa_pipe_ = VK_NULL_HANDLE;
    VkPipeline hud_blit_pipe_ = VK_NULL_HANDLE;

    XrSession session_ = XR_NULL_HANDLE;
    XrSessionState session_state_ = XR_SESSION_STATE_UNKNOWN;
    bool session_running_ = false;
    bool frame_begun_ = false;
    bool should_render_ = false;
    bool has_prev_time_ = false;
    XrTime prev_time_ = 0;
    XrTime predicted_time_ = 0;

    XrSpace local_space_ = XR_NULL_HANDLE;
    XrSpace view_space_ = XR_NULL_HANDLE;
    std::int64_t swapchain_format_ = 0;
    XrSwapchainData eye_sc_[2]{};
    XrSwapchainData cinema_sc_{};
    XrSwapchainData hud_sc_{};
    XrView located_views_[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    Pose last_head_pose_{};
    Pose cinema_quad_pose_{};
    bool has_last_head_pose_ = false;
    bool cinema_quad_anchored_ = false;
    bool cinema_anchored_while_focused_ = false;
    bool cinema_startup_jump_recentered_ = false;
    float cinema_anchored_head_y_ = 0.0f;
    std::uint32_t focused_frames_ = 0;
    bool last_submitted_stereo_ = false;
    std::atomic<bool> cinema_quad_recenter_requested_{true};

    XrActionSet action_set_ = XR_NULL_HANDLE;
    XrPath hand_paths_[2] = {XR_NULL_PATH, XR_NULL_PATH};
    XrSpace hand_spaces_[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE};
    XrAction act_pose_ = XR_NULL_HANDLE;
    XrAction act_thumb_ = XR_NULL_HANDLE;
    XrAction act_trigger_ = XR_NULL_HANDLE;
    XrAction act_grip_ = XR_NULL_HANDLE;
    XrAction act_thumb_click_ = XR_NULL_HANDLE;
    XrAction act_a_ = XR_NULL_HANDLE;
    XrAction act_b_ = XR_NULL_HANDLE;
    XrAction act_x_ = XR_NULL_HANDLE;
    XrAction act_y_ = XR_NULL_HANDLE;
    XrAction act_menu_ = XR_NULL_HANDLE;

    std::uint64_t submitted_frames_ = 0;
    bool quad_rejected_ = false;
    bool hud_quad_rejected_ = false;
    bool logged_first_submit_ = false;
    bool logged_first_stereo_submit_ = false;
    bool logged_first_hud_submit_ = false;
    bool logged_blit_cinema_ = false;
    bool logged_blit_hud_ = false;
    bool logged_blit_eye_[2] = {false, false};
    bool logged_first_sync_ = false;
    bool logged_first_touch_input_ = false;
    int poll_err_logs_ = 0;
    int wait_err_logs_ = 0;
    int begin_err_logs_ = 0;
    int locate_err_logs_ = 0;
    int sync_err_logs_ = 0;
    int blit_err_logs_ = 0;
    int end_err_logs_ = 0;
};

}  // namespace

std::unique_ptr<XrRuntime> create_openxr() {
    auto xr = std::make_unique<OpenXr>();
    if (!xr->init()) return nullptr;
    return xr;
}

}  // namespace armsvr

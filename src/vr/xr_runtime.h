#pragma once
// Source of headset/controller data for one frame. Two implementations: null (no headset: the
// game runs flat and untouched) and OpenXR (ARMSVR_WITH_OPENXR).
#include <cstdint>
#include <memory>
#include <string>

#include "gfx/vk/vk_api.h"
#include "vr/motion.h"

namespace armsvr {

namespace vk {
struct Context;
}

struct XrFrame {
    bool valid = false;           // false = no headset / session not active: hooks pass through
    bool should_render = false;   // from OpenXR XrFrameState::shouldRender
    bool session_running = false;
    Pose head_pose;               // center HMD pose in LOCAL space
    Pose eye_pose[2];             // LOCAL space per eye (0 = left, 1 = right)
    FovTan eye_fov[2] = {};
    ControllerState hand[2];
    float dt = 1.0f / 90.0f;      // seconds since the previous frame
};

class XrRuntime {
public:
    virtual ~XrRuntime() = default;
    virtual const char* name() const = 0;
    virtual bool is_openxr() const { return false; }
    virtual bool poll(XrFrame& out) = 0;  // fills out; false when no frame is available

    // Vulkan session + stereo/cinema swapchain hooks (no-op for NullXr).
    virtual bool attach_vulkan(vk::Context& ctx, std::uint32_t cinema_w, std::uint32_t cinema_h, std::string& error) {
        (void)ctx;
        (void)cinema_w;
        (void)cinema_h;
        (void)error;
        return false;
    }
    virtual void detach_vulkan() {}
    virtual bool blit_eye_to_swapchain(int eye, VkImage src, VkExtent2D src_size, VkRect2D crop,
                                       VkImageLayout src_layout, VkImageView src_view = VK_NULL_HANDLE) {
        (void)eye;
        (void)src;
        (void)src_size;
        (void)crop;
        (void)src_layout;
        (void)src_view;
        return false;
    }
    virtual bool blit_cinema_to_swapchain(VkImage src, VkExtent2D src_size, VkRect2D crop,
                                          VkImageLayout src_layout, VkImageView src_view = VK_NULL_HANDLE) {
        (void)src;
        (void)src_size;
        (void)crop;
        (void)src_layout;
        (void)src_view;
        return false;
    }
    virtual bool blit_hud_to_swapchain(VkImage src, VkExtent2D src_size, VkRect2D crop,
                                       VkImageLayout src_layout, VkImageView src_view = VK_NULL_HANDLE) {
        (void)src;
        (void)src_size;
        (void)crop;
        (void)src_layout;
        (void)src_view;
        return false;
    }
    virtual void end_frame(bool stereo_3d, const Pose* rendered_eye_poses = nullptr,
                           const FovTan* rendered_eye_fovs = nullptr) {
        (void)stereo_3d;
        (void)rendered_eye_poses;
        (void)rendered_eye_fovs;
    }
    virtual void recenter_cinema_quad() {}
    virtual bool is_frame_begun() const { return false; }
    virtual bool is_session_running() const { return false; }
    virtual bool is_session_focused() const { return false; }
    virtual void shutdown() {}
    virtual bool exit_requested() const { return false; }
    virtual std::uint32_t eye_width() const { return 0; }
    virtual std::uint32_t eye_height() const { return 0; }
};

std::unique_ptr<XrRuntime> create_null_xr();
#ifdef ARMSVR_WITH_OPENXR
std::unique_ptr<XrRuntime> create_openxr();  // nullptr if no OpenXR runtime/headset is present
#endif

}  // namespace armsvr

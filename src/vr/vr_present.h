#pragma once
// PresentTarget implementation for VR mode: drives the OpenXR frame loop on the Presentation
// Thread (xrPollEvent -> xrBeginSession -> xrWaitFrame -> xrBeginFrame -> blit -> xrEndFrame)
// and mirrors frames onto the desktop window without 60 Hz desktop throttling.
#include <memory>
#include <mutex>

#include "gfx/vk/present.h"

namespace armsvr {

class XrRuntime;
struct VrBridge;

class VrPresentTarget final : public vk::PresentTarget {
public:
    VrPresentTarget(XrRuntime* xr, VrBridge* bridge);
    ~VrPresentTarget() override;

    bool create(vk::Context& ctx, std::uint32_t width, std::uint32_t height, std::string& error);

    bool is_vr_target() const override { return true; }
    bool capture_vr_eye(int eye, VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                        VkImageView src_view = VK_NULL_HANDLE) override;
    bool capture_vr_hud(VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                        VkImageView src_view = VK_NULL_HANDLE) override;
    bool present(VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                 VkImageView src_view = VK_NULL_HANDLE) override;
    void set_present_interval(std::uint32_t interval) override;
    void set_wait_unlock_mutex(std::mutex* mu) override;

private:
    XrRuntime* xr_ = nullptr;
    VrBridge* bridge_ = nullptr;
    std::mutex* wait_unlock_mu_ = nullptr;
    std::unique_ptr<vk::DesktopWindow> mirror_;
    bool eye0_captured_ = false;
    bool eye0_mirrored_ = false;
};

}  // namespace armsvr

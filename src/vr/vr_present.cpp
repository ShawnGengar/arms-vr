#include "vr/vr_present.h"

#include <chrono>
#include <thread>

#include "runtime/host_settings.h"
#include "runtime/nn_os_sync.h"
#include "vr/game_hooks.h"
#include "vr/xr_runtime.h"

namespace armsvr {
namespace {

std::int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct ScopedUnlock {
    std::mutex* m = nullptr;
    explicit ScopedUnlock(std::mutex* mu) : m(mu) {
        if (m) m->unlock();
    }
    ~ScopedUnlock() {
        if (m) m->lock();
    }
};

}  // namespace

VrPresentTarget::VrPresentTarget(XrRuntime* xr, VrBridge* bridge) : xr_(xr), bridge_(bridge) {}

VrPresentTarget::~VrPresentTarget() {
    if (bridge_) bridge_->abort_stereo_wait();
    if (xr_) xr_->detach_vulkan();
}

bool VrPresentTarget::create(vk::Context& ctx, std::uint32_t width, std::uint32_t height, std::string& error) {
    if (!xr_) return error = "null XrRuntime", false;
    auto desktop = std::make_unique<vk::DesktopWindow>();
    desktop->set_vr_mirror_mode(true);
    if (!desktop->create(ctx, width, height, error)) return false;
    if (!xr_->attach_vulkan(ctx, width, height, error)) return false;
    mirror_ = std::move(desktop);
    return true;
}

bool VrPresentTarget::capture_vr_eye(int eye, VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                                     VkImageView src_view) {
    if (!xr_ || xr_->exit_requested()) return false;
    if (!xr_->is_frame_begun()) {
        XrFrame polled{};
        bool polled_ok = false;
        {
            ScopedUnlock ulk(wait_unlock_mu_);
            polled_ok = xr_->poll(polled);
        }
        if (bridge_) bridge_->publish_vr_frame(polled, polled_ok);
    }
    bool blitted = false;
    {
        ScopedUnlock ulk(wait_unlock_mu_);
        blitted = xr_->blit_eye_to_swapchain(eye, src, size, crop, layout, src_view);
    }
    if (eye == 0) {
        eye0_captured_ = blitted;
        if (mirror_) {
            eye0_mirrored_ = true;
            if (!host_vr_desktop_mirror()) {
                if (mirror_->is_closed()) return false;
            } else if (!mirror_->present(src, size, crop, layout, src_view)) {
                return false;
            }
        }
    }
    return blitted || mirror_;
}

bool VrPresentTarget::capture_vr_hud(VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                                     VkImageView src_view) {
    if (!xr_ || xr_->exit_requested() || !xr_->is_frame_begun()) return false;
    ScopedUnlock ulk(wait_unlock_mu_);
    return xr_->blit_hud_to_swapchain(src, size, crop, layout, src_view);
}

bool VrPresentTarget::present(VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                              VkImageView src_view) {
    if (!xr_ || xr_->exit_requested()) {
        if (bridge_) bridge_->abort_stereo_wait();
        return false;
    }

    const StereoPhase phase = bridge_ ? bridge_->current_stereo_phase() : StereoPhase::Inactive;

    // Eye 0 pass of a FirstPerson6Dof stereo frame: begin OpenXR frame, blit left eye, wake main thread for Eye 1.
    if (phase == StereoPhase::Eye0Pending) {
        XrFrame polled{};
        bool polled_ok = false;
        {
            ScopedUnlock ulk(wait_unlock_mu_);
            polled_ok = xr_->poll(polled);
        }
        if (bridge_) bridge_->publish_vr_frame(polled, polled_ok);
        {
            ScopedUnlock ulk(wait_unlock_mu_);
            eye0_captured_ = xr_->is_frame_begun() && xr_->blit_eye_to_swapchain(0, src, size, crop, layout, src_view);
        }
        eye0_mirrored_ = false;
        if (xr_->exit_requested()) {
            if (bridge_) bridge_->abort_stereo_wait();
            return false;
        }
        if (bridge_) bridge_->mark_stereo_eye0_presented();
        return true;
    }

    // Eye 1 pass of a FirstPerson6Dof stereo frame: blit right eye, submit StereoProjection layer, mirror to desktop.
    if (phase == StereoPhase::Eye1Pending) {
        const XrFrame rendered = bridge_ ? bridge_->stereo_frame_for_submit() : XrFrame{};
        bool mirror_ok = true;
        if (xr_->is_frame_begun()) {
            ScopedUnlock ulk(wait_unlock_mu_);
            if (eye0_captured_ && xr_->blit_eye_to_swapchain(1, src, size, crop, layout, src_view)) {
                xr_->end_frame(true, rendered.valid ? rendered.eye_pose : nullptr,
                               rendered.valid ? rendered.eye_fov : nullptr);
            } else {
                xr_->blit_cinema_to_swapchain(src, size, crop, layout, src_view);
                xr_->end_frame(false);
            }
            notify_display_vsync(steady_now_ns());
        } else {
            notify_display_vsync(steady_now_ns());
        }
        if (mirror_) {
            if (!host_vr_desktop_mirror()) {
                mirror_ok = !mirror_->is_closed();
            } else {
                mirror_ok = mirror_->present(src, size, crop, layout, src_view);
            }
        }
        eye0_captured_ = false;
        eye0_mirrored_ = false;
        if (!mirror_ok || xr_->exit_requested()) {
            if (bridge_) bridge_->abort_stereo_wait();
            return false;
        }
        if (bridge_) bridge_->mark_stereo_eye1_presented();
        return true;
    }

    // Cinema2D / menu pass: single-eye OpenXR quad submission + desktop mirror.
    if (!xr_->is_frame_begun()) {
        XrFrame polled{};
        bool polled_ok = false;
        {
            ScopedUnlock ulk(wait_unlock_mu_);
            polled_ok = xr_->poll(polled);
        }
        if (bridge_) bridge_->publish_vr_frame(polled, polled_ok);
    }

    if (xr_->is_frame_begun()) {
        {
            ScopedUnlock ulk(wait_unlock_mu_);
            xr_->blit_cinema_to_swapchain(src, size, crop, layout, src_view);
            xr_->end_frame(false);
            notify_display_vsync(steady_now_ns());
        }
        if (mirror_) {
            const bool m_ok = host_vr_desktop_mirror() ? mirror_->present(src, size, crop, layout, src_view)
                                                       : !mirror_->is_closed();
            if (!m_ok) {
                if (bridge_) bridge_->abort_stereo_wait();
                return false;
            }
        }
    } else {
        // Session not yet READY/RUNNING: mirror to desktop and pace briefly so we don't spin at 250+ FPS.
        if (mirror_) {
            const bool m_ok = host_vr_desktop_mirror() ? mirror_->present(src, size, crop, layout, src_view)
                                                       : !mirror_->is_closed();
            if (!m_ok) {
                if (bridge_) bridge_->abort_stereo_wait();
                return false;
            }
        }
        {
            ScopedUnlock ulk(wait_unlock_mu_);
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            notify_display_vsync(steady_now_ns());
        }
    }

    eye0_captured_ = false;
    eye0_mirrored_ = false;
    return !xr_->exit_requested();
}

void VrPresentTarget::set_present_interval(std::uint32_t interval) {
    if (mirror_) mirror_->set_present_interval(interval);
}

void VrPresentTarget::set_wait_unlock_mutex(std::mutex* mu) {
    wait_unlock_mu_ = mu;
    if (mirror_) mirror_->set_wait_unlock_mutex(mu);
}

}  // namespace armsvr

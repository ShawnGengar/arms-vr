#pragma once
// Where a finished game frame goes. The game renders into its own NVN window textures; presenting
// copies one of them to the target. Today: a desktop window (DesktopWindow). Later: the OpenXR
// swapchains, one present per eye with the same call.
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gfx/vk/hud_pacer.h"
#include "gfx/vk/vk_context.h"
#include "runtime/host_settings.h"
#include "runtime/nn_audio.h"

namespace armsvr::vk {

class PresentTarget {
public:
    virtual ~PresentTarget() = default;
    // Copies `crop` from `src` (in `layout`, left in the same layout) to the target and shows it. False = target gone (window closed).
    // `src_view` is an optional 2D UNORM sampled image view of `src` used when post-processing (FXAA / FSR 1.0) is enabled.
    virtual bool present(VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                         VkImageView src_view = VK_NULL_HANDLE) = 0;
    virtual bool is_vr_target() const { return false; }
    virtual bool is_closed() const { return false; }
    virtual bool capture_vr_eye(int eye, VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                                VkImageView src_view = VK_NULL_HANDLE) {
        (void)eye;
        (void)src;
        (void)size;
        (void)crop;
        (void)layout;
        (void)src_view;
        return false;
    }
    virtual bool capture_vr_hud(VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                                VkImageView src_view = VK_NULL_HANDLE) {
        (void)src;
        (void)size;
        (void)crop;
        (void)layout;
        (void)src_view;
        return false;
    }
    virtual void set_present_interval(std::uint32_t interval) { (void)interval; }
    virtual void set_wait_unlock_mutex(std::mutex* mu) { (void)mu; }
    bool present(VkImage src, VkExtent2D size, VkImageLayout layout) {
        return present(src, size, {{0, 0}, size}, layout, VK_NULL_HANDLE);
    }
};

using PresentTargetFactory =
    std::function<std::unique_ptr<PresentTarget>(Context&, std::uint32_t width, std::uint32_t height, std::string& error)>;
void set_present_target_factory(PresentTargetFactory factory);
PresentTargetFactory get_present_target_factory();

// Win32 window + VkSurfaceKHR + swapchain. Supports Windowed/Borderless/Fullscreen (Alt+Enter),
// optional FXAA / FSR 1.0 (EASU + RCAS) post-processing, 60 Hz pacing, and an F1 live settings menu.
class DesktopWindow final : public PresentTarget {
public:
    ~DesktopWindow() override;
    using PresentTarget::present;
    bool create(Context& ctx, std::uint32_t width, std::uint32_t height, std::string& error);
    bool present(VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout,
                 VkImageView src_view = VK_NULL_HANDLE) override;
    void set_present_interval(std::uint32_t interval) override {
        present_interval_.store(interval, std::memory_order_relaxed);
    }
    void set_wait_unlock_mutex(std::mutex* mu) override { wait_unlock_mu_ = mu; }
    bool is_closed() const override { return closed_.load(std::memory_order_relaxed); }
    void set_vr_mirror_mode(bool enabled) { vr_mirror_mode_.store(enabled, std::memory_order_relaxed); }

private:
    friend struct DesktopWindowAccess;
    bool create_swapchain(std::string& error);
    void destroy_swapchain();
    bool create_hud_buffers();
    void destroy_hud_buffers();
    bool create_post_resources();
    void destroy_post_resources();
    bool ensure_fsr_intermediate(std::uint32_t w, std::uint32_t h);
    void destroy_fsr_intermediate();
    std::uint32_t query_monitor_hz() const;
    void wait_until_ns(std::int64_t deadline_ns);
    void post_window_title(const std::wstring& title);

    // Window mode & settings dialog (all invoked strictly on msg_thread_).
    void apply_window_mode(WindowMode mode);
    void toggle_fullscreen_hotkey();
    void toggle_settings_window();
    void create_settings_window();
    void refresh_settings_controls();
    void hide_settings_window();

    static constexpr std::uint32_t kPresentSlots = 3;
    Context* ctx_ = nullptr;
    HWND hwnd_ = nullptr;
    HWND settings_hwnd_ = nullptr;
    HFONT ui_font_ = nullptr;
    std::vector<audio::AudioOutputDevice> settings_audio_devices_;
    bool populating_settings_ = false;
    WindowMode active_window_mode_ = WindowMode::Windowed;
    WindowMode last_non_windowed_mode_ = WindowMode::Borderless;
    RECT windowed_rect_{0, 0, 1280, 720};
    bool has_windowed_rect_ = false;
    std::thread msg_thread_;
    std::atomic<bool> closed_{false};
    std::atomic<bool> resized_{false};
    std::atomic<bool> vr_mirror_mode_{false};
    std::atomic<std::uint32_t> present_interval_{1};
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    VkPresentModeKHR active_present_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    PresentModePref created_present_pref_ = PresentModePref::Auto;
    TargetFps last_target_fps_ = TargetFps::Fps60;
    bool has_mailbox_ = false;
    bool has_immediate_ = false;
    std::uint32_t monitor_hz_ = 60;
    std::uint32_t image_count_ = 0;
    VkImage images_[8] = {};
    VkImageView image_views_[8] = {};
    VkSemaphore acquired_[kPresentSlots] = {};
    VkSemaphore rendered_[8] = {};
    VkFence done_[kPresentSlots] = {};
    VkFence image_fences_[8] = {};
    VkCommandBuffer cb_[kPresentSlots] = {};
    std::uint32_t frame_slot_ = 0;

    // Post-processing (FXAA / FSR 1.0 EASU + RCAS) Vulkan resources.
    VkSampler post_sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout post_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout post_pipe_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool post_desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet post_ds_pass1_[kPresentSlots] = {};
    VkDescriptorSet post_ds_pass2_[kPresentSlots] = {};
    VkPipeline post_pipe_fxaa_ = VK_NULL_HANDLE;
    VkPipeline post_pipe_easu_ = VK_NULL_HANDLE;
    VkPipeline post_pipe_rcas_ = VK_NULL_HANDLE;
    VkFormat post_pipe_format_ = VK_FORMAT_UNDEFINED;
    VkImage fsr_img_[kPresentSlots] = {};
    VkDeviceMemory fsr_mem_[kPresentSlots] = {};
    VkImageView fsr_view_[kPresentSlots] = {};
    std::uint32_t fsr_w_ = 0;
    std::uint32_t fsr_h_ = 0;

    // Lightweight Vulkan HUD staging buffers (one per present slot, synced by done_[s]).
    VkBuffer hud_buf_[kPresentSlots] = {};
    VkDeviceMemory hud_mem_[kPresentSlots] = {};
    void* hud_ptr_[kPresentSlots] = {};
    std::uint64_t hud_slot_gen_[kPresentSlots] = {};
    std::uint64_t hud_gen_ = 1;
    std::string hud_text_ = "--.- FPS | --.-- ms";
    double hud_fps_ = 60.0;

    // 60 Hz frame pacing & FPS telemetry.
    FramePacer pacer_{};
    FpsTracker fps_tracker_{};
    HANDLE pace_timer_ = nullptr;
    std::mutex* wait_unlock_mu_ = nullptr;
    std::int64_t last_hud_update_ns_ = 0;
    std::int64_t last_vr_mirror_ns_ = 0;
    std::uint32_t last_vr_mirror_slot_ = 0;
    bool has_vr_mirror_slot_ = false;
    bool last_title_had_fps_ = false;
    std::mutex title_mu_;
    std::wstring pending_title_;
};

}  // namespace armsvr::vk

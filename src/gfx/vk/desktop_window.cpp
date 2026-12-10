#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <string>
#include <vector>

#include "gfx/vk/present.h"
#include "gfx/vk/present_shaders_spv.h"
#include "runtime/desktop_input.h"
#include "runtime/nn_os_sync.h"

namespace armsvr::vk {
namespace {

std::mutex g_present_factory_mu;
PresentTargetFactory g_present_factory;

constexpr UINT kMsgUpdateTitle = WM_APP + 1;
constexpr UINT kMsgApplyWindowMode = WM_APP + 2;
constexpr int kIdChkFps = 1001;
constexpr int kIdComboAudio = 1002;
constexpr int kIdBtnRefreshAudio = 1003;
constexpr int kIdComboPresent = 1004;
constexpr int kIdComboTargetFps = 1005;
constexpr int kIdStaticAudioActive = 1006;
constexpr int kIdBtnClose = 1007;
constexpr int kIdComboWindowMode = 1008;
constexpr int kIdComboResScale = 1009;
constexpr int kIdComboAniso = 1010;
constexpr int kIdComboPost = 1011;
constexpr int kIdComboControllerStyle = 1012;

struct PresentPushConstants {
    float src_w, src_h;
    float crop_x, crop_y;
    float crop_w, crop_h;
    float dst_w, dst_h;
};
static_assert(sizeof(PresentPushConstants) == 32);

void transition_image(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to,
                      VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                      VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

std::int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int need = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (need <= 1) return {};
    std::wstring out(static_cast<std::size_t>(need - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), need);
    return out;
}

const char* present_mode_name(VkPresentModeKHR m) {
    switch (m) {
        case VK_PRESENT_MODE_IMMEDIATE_KHR: return "IMMEDIATE";
        case VK_PRESENT_MODE_MAILBOX_KHR: return "MAILBOX";
        case VK_PRESENT_MODE_FIFO_KHR: return "FIFO";
        case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_RELAXED";
        default: return "OTHER";
    }
}

bool format_is_hud_compatible(VkFormat f, bool& out_bgra) {
    switch (f) {
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
            out_bgra = true;
            return true;
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
            out_bgra = false;
            return true;
        default:
            return false;
    }
}

void barrier(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
}

HFONT create_ui_font() {
    NONCLIENTMETRICSW ncm{};
    ncm.cbSize = sizeof(ncm);
    if (SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof(ncm), &ncm, 0)) {
        if (HFONT f = CreateFontIndirectW(&ncm.lfMessageFont)) return f;
    }
    return reinterpret_cast<HFONT>(GetStockObject(DEFAULT_GUI_FONT));
}

}  // namespace

struct DesktopWindowAccess {
    static LRESULT CALLBACK wnd_proc(HWND h, UINT msg, WPARAM w, LPARAM l) {
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(l);
            SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcW(h, msg, w, l);
        }
        auto* self = reinterpret_cast<DesktopWindow*>(GetWindowLongPtrW(h, GWLP_USERDATA));
        switch (msg) {
            case WM_CLOSE:
                if (self) {
                    self->closed_.store(true, std::memory_order_relaxed);
                    if (self->settings_hwnd_) {
                        DestroyWindow(self->settings_hwnd_);
                        self->settings_hwnd_ = nullptr;
                    }
                }
                desktop_input_clear_keys();
                DestroyWindow(h);
                return 0;
            case WM_DESTROY:
                if (self && self->ui_font_) {
                    DeleteObject(self->ui_font_);
                    self->ui_font_ = nullptr;
                }
                PostQuitMessage(0);
                return 0;
            case kMsgUpdateTitle:
                if (self) {
                    std::wstring title;
                    {
                        std::lock_guard<std::mutex> lk(self->title_mu_);
                        title = self->pending_title_;
                    }
                    if (!title.empty()) SetWindowTextW(h, title.c_str());
                }
                return 0;
            case kMsgApplyWindowMode:
                if (self) self->apply_window_mode(static_cast<WindowMode>(w));
                return 0;
            case WM_ACTIVATEAPP:
                if (self && self->active_window_mode_ == WindowMode::Fullscreen) {
                    const bool active =
                        (w != FALSE) && !(self->settings_hwnd_ && IsWindowVisible(self->settings_hwnd_));
                    SetWindowPos(h, active ? HWND_TOPMOST : HWND_NOTOPMOST, 0, 0, 0, 0,
                                 SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
                }
                break;
            case WM_SIZE:
                if (self && w != SIZE_MINIMIZED) self->resized_.store(true, std::memory_order_relaxed);
                break;
            case 0x02E0: {  // WM_DPICHANGED
                const auto* nr = reinterpret_cast<const RECT*>(l);
                SetWindowPos(h, nullptr, nr->left, nr->top, nr->right - nr->left, nr->bottom - nr->top,
                             SWP_NOZORDER | SWP_NOACTIVATE);
                if (self) self->resized_.store(true, std::memory_order_relaxed);
                return 0;
            }
            case WM_KILLFOCUS:
                desktop_input_clear_keys();
                break;
            case WM_LBUTTONDOWN:
            case WM_RBUTTONDOWN:
                SetFocus(h);
                break;
            case WM_KEYDOWN:
                if (w == VK_F1) return 0;
                desktop_input_key(static_cast<std::uint32_t>(w), true);
                return 0;
            case WM_KEYUP:
                if (w == VK_F1) return 0;
                desktop_input_key(static_cast<std::uint32_t>(w), false);
                return 0;
            case WM_SYSKEYDOWN:
                if (w == VK_RETURN && (l & (1LL << 29)) != 0) {
                    if (self && (l & (1LL << 30)) == 0) self->toggle_fullscreen_hotkey();
                    return 0;
                }
                desktop_input_key(static_cast<std::uint32_t>(w), true);
                break;
            case WM_SYSKEYUP:
                if (w == VK_RETURN && (l & (1LL << 29)) != 0) return 0;
                desktop_input_key(static_cast<std::uint32_t>(w), false);
                break;
            case WM_SYSCHAR:
                if (w == VK_RETURN) return 0;
                break;
            default: break;
        }
        return DefWindowProcW(h, msg, w, l);
    }

    static LRESULT CALLBACK settings_wnd_proc(HWND h, UINT msg, WPARAM w, LPARAM l) {
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(l);
            SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcW(h, msg, w, l);
        }
        auto* self = reinterpret_cast<DesktopWindow*>(GetWindowLongPtrW(h, GWLP_USERDATA));
        switch (msg) {
            case WM_CLOSE:
                if (self) self->hide_settings_window();
                return 0;
            case WM_DESTROY:
                if (self) self->settings_hwnd_ = nullptr;
                return 0;
            case WM_CTLCOLORSTATIC: {
                HDC hdc = reinterpret_cast<HDC>(w);
                SetBkMode(hdc, TRANSPARENT);
                return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_BTNFACE));
            }
            case WM_COMMAND: {
                if (!self || self->populating_settings_) return 0;
                const int id = LOWORD(w);
                const int code = HIWORD(w);
                if (id == kIdChkFps && code == BN_CLICKED) {
                    HostSettings hs = host_settings();
                    hs.show_fps = (SendDlgItemMessageW(h, kIdChkFps, BM_GETCHECK, 0, 0) == BST_CHECKED);
                    update_host_settings(hs, true);
                    return 0;
                }
                if (id == kIdComboTargetFps && code == CBN_SELCHANGE) {
                    HostSettings hs = host_settings();
                    hs.target_fps = target_fps_from_index(SendDlgItemMessageW(h, kIdComboTargetFps, CB_GETCURSEL, 0, 0));
                    update_host_settings(hs, true);
                    return 0;
                }
                if (id == kIdComboWindowMode && code == CBN_SELCHANGE) {
                    const LRESULT idx = SendDlgItemMessageW(h, kIdComboWindowMode, CB_GETCURSEL, 0, 0);
                    const WindowMode wm = (idx == 1) ? WindowMode::Borderless
                                        : (idx == 2) ? WindowMode::Fullscreen
                                                     : WindowMode::Windowed;
                    HostSettings hs = host_settings();
                    hs.window_mode = wm;
                    update_host_settings(hs, true);
                    self->apply_window_mode(wm);
                    return 0;
                }
                if (id == kIdComboResScale && code == CBN_SELCHANGE) {
                    const LRESULT idx = SendDlgItemMessageW(h, kIdComboResScale, CB_GETCURSEL, 0, 0);
                    HostSettings hs = host_settings();
                    hs.resolution_scale = (idx == 1) ? ResolutionScale::X1_5
                                        : (idx == 2) ? ResolutionScale::X2
                                                     : ResolutionScale::X1;
                    update_host_settings(hs, true);
                    return 0;
                }
                if (id == kIdComboAniso && code == CBN_SELCHANGE) {
                    const LRESULT idx = SendDlgItemMessageW(h, kIdComboAniso, CB_GETCURSEL, 0, 0);
                    HostSettings hs = host_settings();
                    hs.anisotropy = (idx == 1) ? AnisotropyLevel::X4
                                  : (idx == 2) ? AnisotropyLevel::X8
                                  : (idx == 3) ? AnisotropyLevel::X16
                                               : AnisotropyLevel::Off;
                    update_host_settings(hs, true);
                    return 0;
                }
                if (id == kIdComboPost && code == CBN_SELCHANGE) {
                    const LRESULT idx = SendDlgItemMessageW(h, kIdComboPost, CB_GETCURSEL, 0, 0);
                    HostSettings hs = host_settings();
                    hs.post_process = (idx == 1) ? PostProcessMode::Fxaa
                                    : (idx == 2) ? PostProcessMode::Fsr1
                                                 : PostProcessMode::Off;
                    update_host_settings(hs, true);
                    return 0;
                }
                if (id == kIdComboPresent && code == CBN_SELCHANGE) {
                    const LRESULT idx = SendDlgItemMessageW(h, kIdComboPresent, CB_GETCURSEL, 0, 0);
                    HostSettings hs = host_settings();
                    hs.present_mode = (idx == 1) ? PresentModePref::Mailbox
                                    : (idx == 2) ? PresentModePref::Fifo
                                                 : PresentModePref::Auto;
                    update_host_settings(hs, true);
                    return 0;
                }
                if (id == kIdComboControllerStyle && code == CBN_SELCHANGE) {
                    HostSettings hs = host_settings();
                    hs.controller_style =
                        controller_style_from_index(SendDlgItemMessageW(h, kIdComboControllerStyle, CB_GETCURSEL, 0, 0));
                    update_host_settings(hs, true);
                    return 0;
                }
                if (id == kIdComboAudio && code == CBN_SELCHANGE) {
                    const LRESULT idx = SendDlgItemMessageW(h, kIdComboAudio, CB_GETCURSEL, 0, 0);
                    std::string dev_id;
                    if (idx > 0 && static_cast<std::size_t>(idx - 1) < self->settings_audio_devices_.size())
                        dev_id = self->settings_audio_devices_[static_cast<std::size_t>(idx - 1)].id;
                    HostSettings hs = host_settings();
                    hs.audio_device_id = dev_id;
                    update_host_settings(hs, true);
                    audio::set_preferred_output_device(dev_id);
                    SetDlgItemTextW(h, kIdStaticAudioActive, L"Attivo: aggiornamento dispositivo...");
                    SetTimer(h, 1, 200, nullptr);
                    return 0;
                }
                if (id == kIdBtnRefreshAudio && code == BN_CLICKED) {
                    self->refresh_settings_controls();
                    return 0;
                }
                if ((id == kIdBtnClose && code == BN_CLICKED) || id == IDCANCEL) {
                    self->hide_settings_window();
                    return 0;
                }
                break;
            }
            case WM_TIMER:
                if (w == 1) {
                    KillTimer(h, 1);
                    const std::string active = audio::active_output_device_name();
                    const std::wstring txt = L"Attivo: " + utf8_to_wide(active.empty() ? "(in attesa avvio audio)" : active);
                    SetDlgItemTextW(h, kIdStaticAudioActive, txt.c_str());
                    return 0;
                }
                break;
            default: break;
        }
        return DefWindowProcW(h, msg, w, l);
    }
};

void DesktopWindow::apply_window_mode(WindowMode mode) {
    if (!hwnd_) return;
    if (active_window_mode_ == WindowMode::Windowed && mode != WindowMode::Windowed) {
        if (GetWindowRect(hwnd_, &windowed_rect_)) has_windowed_rect_ = true;
    }
    active_window_mode_ = mode;
    if (mode != WindowMode::Windowed) last_non_windowed_mode_ = mode;

    if (mode == WindowMode::Windowed) {
        SetWindowLongPtrW(hwnd_, GWL_STYLE, WS_OVERLAPPEDWINDOW | WS_VISIBLE);
        const int x = windowed_rect_.left;
        const int y = windowed_rect_.top;
        const int w = std::max<int>(320, windowed_rect_.right - windowed_rect_.left);
        const int h = std::max<int>(180, windowed_rect_.bottom - windowed_rect_.top);
        SetWindowPos(hwnd_, HWND_NOTOPMOST, x, y, w, h, SWP_FRAMECHANGED | SWP_SHOWWINDOW);
    } else {
        RECT mr{0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)};
        if (HMONITOR mon = MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST)) {
            MONITORINFO mi{sizeof(mi)};
            if (GetMonitorInfoW(mon, &mi)) mr = mi.rcMonitor;
        }
        SetWindowLongPtrW(hwnd_, GWL_STYLE, WS_POPUP | WS_VISIBLE);
        const bool want_top = (mode == WindowMode::Fullscreen) && !(settings_hwnd_ && IsWindowVisible(settings_hwnd_));
        SetWindowPos(hwnd_, want_top ? HWND_TOPMOST : HWND_NOTOPMOST, mr.left, mr.top, mr.right - mr.left, mr.bottom - mr.top,
                     SWP_FRAMECHANGED | SWP_NOOWNERZORDER | SWP_SHOWWINDOW);
    }
    resized_.store(true, std::memory_order_relaxed);
}

void DesktopWindow::toggle_fullscreen_hotkey() {
    const WindowMode target =
        (active_window_mode_ == WindowMode::Windowed) ? last_non_windowed_mode_ : WindowMode::Windowed;
    apply_window_mode(target);
    HostSettings hs = host_settings();
    hs.window_mode = target;
    update_host_settings(hs, true);
    if (settings_hwnd_ && IsWindowVisible(settings_hwnd_)) refresh_settings_controls();
}

void DesktopWindow::create_settings_window() {
    if (settings_hwnd_ || !hwnd_) return;
    const HINSTANCE inst = GetModuleHandleW(nullptr);
    static bool class_registered = false;
    if (!class_registered) {
        WNDCLASSEXW wc{sizeof wc};
        wc.lpfnWndProc = DesktopWindowAccess::settings_wnd_proc;
        wc.hInstance = inst;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
        wc.lpszClassName = L"arms-vr-settings";
        RegisterClassExW(&wc);
        class_registered = true;
    }

    if (!ui_font_) ui_font_ = create_ui_font();

    constexpr int kW = 500, kH = 516;
    RECT wr{};
    GetWindowRect(hwnd_, &wr);
    const int x = wr.left + std::max(20, static_cast<int>((wr.right - wr.left - kW) / 2));
    const int y = wr.top + std::max(20, static_cast<int>((wr.bottom - wr.top - kH) / 2));

    const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU;
    RECT adj{0, 0, kW, kH};
    AdjustWindowRect(&adj, style, FALSE);
    settings_hwnd_ = CreateWindowExW(WS_EX_TOOLWINDOW, L"arms-vr-settings", L"Impostazioni rapide \u2014 arms-vr (F1)",
                                     style, x, y, adj.right - adj.left, adj.bottom - adj.top, hwnd_, nullptr, inst, this);
    if (!settings_hwnd_) return;

    auto add_ctrl = [&](const wchar_t* cls, const wchar_t* text, DWORD st, int cx, int cy, int cw, int ch, int id) -> HWND {
        HWND c = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | st, cx, cy, cw, ch, settings_hwnd_,
                                 reinterpret_cast<HMENU>(static_cast<std::intptr_t>(id)), inst, nullptr);
        if (c && ui_font_) SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(ui_font_), TRUE);
        return c;
    };

    add_ctrl(L"STATIC", L"Modalit\u00e0 finestra (Alt+Invio):", 0, 16, 16, 220, 18, 0);
    HWND cb_win = add_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 240, 12, 244, 120, kIdComboWindowMode);
    if (cb_win) {
        SendMessageW(cb_win, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Finestra"));
        SendMessageW(cb_win, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Senza bordi (Borderless Fullscreen)"));
        SendMessageW(cb_win, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Schermo intero"));
    }

    add_ctrl(L"STATIC", L"Scala risoluzione interna:", 0, 16, 48, 220, 18, 0);
    HWND cb_res = add_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 240, 44, 244, 120, kIdComboResScale);
    if (cb_res) {
        SendMessageW(cb_res, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"1x (1080p nativa)"));
        SendMessageW(cb_res, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"1.5x (1440p)"));
        SendMessageW(cb_res, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"2x (4K)"));
    }

    add_ctrl(L"STATIC", L"Filtro Anisotropico (3D):", 0, 16, 80, 220, 18, 0);
    HWND cb_aniso = add_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 240, 76, 244, 120, kIdComboAniso);
    if (cb_aniso) {
        SendMessageW(cb_aniso, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Off"));
        SendMessageW(cb_aniso, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"4x"));
        SendMessageW(cb_aniso, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"8x"));
        SendMessageW(cb_aniso, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"16x"));
    }

    add_ctrl(L"STATIC", L"Post-processing / Upscaling:", 0, 16, 112, 220, 18, 0);
    HWND cb_post = add_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 240, 108, 244, 120, kIdComboPost);
    if (cb_post) {
        SendMessageW(cb_post, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Off"));
        SendMessageW(cb_post, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"FXAA"));
        SendMessageW(cb_post, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"FSR 1.0 (EASU + RCAS)"));
    }

    add_ctrl(L"STATIC", L"Present Mode (swapchain):", 0, 16, 144, 220, 18, 0);
    HWND cb_pres = add_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 240, 140, 244, 120, kIdComboPresent);
    if (cb_pres) {
        SendMessageW(cb_pres, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Auto (MAILBOX se disp., else FIFO)"));
        SendMessageW(cb_pres, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"MAILBOX (triplo buffering)"));
        SendMessageW(cb_pres, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"FIFO (VSync hardware)"));
    }

    add_ctrl(L"STATIC", L"Target FPS (presentazione):", 0, 16, 180, 220, 18, 0);
    HWND cb_fps = add_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 240, 176, 244, 160, kIdComboTargetFps);
    if (cb_fps)
        for (const wchar_t* label : kTargetFpsLabels) SendMessageW(cb_fps, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label));
    add_ctrl(L"BUTTON", L"Mostra contatore FPS (overlay in alto a sinistra e barra del titolo)",
             BS_AUTOCHECKBOX | WS_TABSTOP, 16, 210, 468, 22, kIdChkFps);

    add_ctrl(L"STATIC", L"Dispositivo di uscita audio (WASAPI):", 0, 16, 244, 280, 18, 0);
    add_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 16, 266, 384, 200, kIdComboAudio);
    add_ctrl(L"BUTTON", L"Aggiorna", BS_PUSHBUTTON | WS_TABSTOP, 408, 265, 76, 24, kIdBtnRefreshAudio);
    add_ctrl(L"STATIC", L"Attivo: -", SS_ENDELLIPSIS, 16, 298, 468, 18, kIdStaticAudioActive);

    add_ctrl(L"STATIC", L"Stile icone / Controller:", 0, 16, 330, 220, 18, 0);
    HWND cb_cstyle = add_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 240, 326, 244, 160,
                              kIdComboControllerStyle);
    if (cb_cstyle)
        for (const wchar_t* label : kControllerStyleLabels)
            SendMessageW(cb_cstyle, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label));

    add_ctrl(L"STATIC",
             L"ARMS simula a passo fisso 60 Hz: il gameplay resta sempre a velocit\u00e0 1x.\nAlt+Invio alterna Schermo intero/Finestra. Impostazioni salvate in arms_vr.ini.",
             0, 16, 414, 468, 50, 0);
    add_ctrl(L"BUTTON", L"Chiudi", BS_DEFPUSHBUTTON | WS_TABSTOP, 396, 476, 88, 26, kIdBtnClose);
}

void DesktopWindow::refresh_settings_controls() {
    if (!settings_hwnd_) return;
    populating_settings_ = true;
    const HostSettings hs = host_settings();
    SendDlgItemMessageW(settings_hwnd_, kIdComboWindowMode, CB_SETCURSEL,
                        hs.window_mode == WindowMode::Borderless ? 1 : (hs.window_mode == WindowMode::Fullscreen ? 2 : 0), 0);
    SendDlgItemMessageW(settings_hwnd_, kIdComboResScale, CB_SETCURSEL,
                        hs.resolution_scale == ResolutionScale::X1_5 ? 1 : (hs.resolution_scale == ResolutionScale::X2 ? 2 : 0),
                        0);
    SendDlgItemMessageW(settings_hwnd_, kIdComboAniso, CB_SETCURSEL,
                        hs.anisotropy == AnisotropyLevel::X4    ? 1
                        : hs.anisotropy == AnisotropyLevel::X8  ? 2
                        : hs.anisotropy == AnisotropyLevel::X16 ? 3
                                                                : 0,
                        0);
    SendDlgItemMessageW(settings_hwnd_, kIdComboPost, CB_SETCURSEL,
                        hs.post_process == PostProcessMode::Fxaa ? 1 : (hs.post_process == PostProcessMode::Fsr1 ? 2 : 0), 0);
    const int pres_idx = (hs.present_mode == PresentModePref::Mailbox) ? 1
                       : (hs.present_mode == PresentModePref::Fifo)    ? 2
                                                                       : 0;
    SendDlgItemMessageW(settings_hwnd_, kIdComboPresent, CB_SETCURSEL, pres_idx, 0);
    SendDlgItemMessageW(settings_hwnd_, kIdComboTargetFps, CB_SETCURSEL, target_fps_index(hs.target_fps), 0);
    SendDlgItemMessageW(settings_hwnd_, kIdChkFps, BM_SETCHECK, hs.show_fps ? BST_CHECKED : BST_UNCHECKED, 0);
    SendDlgItemMessageW(settings_hwnd_, kIdComboControllerStyle, CB_SETCURSEL, controller_style_index(hs.controller_style), 0);

    HWND cb_audio = GetDlgItem(settings_hwnd_, kIdComboAudio);
    if (cb_audio) {
        SendMessageW(cb_audio, CB_RESETCONTENT, 0, 0);
        SendMessageW(cb_audio, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Predefinito di Windows (eMultimedia, automatico)"));
        settings_audio_devices_ = audio::enumerate_output_devices();
        int sel_idx = 0;
        for (std::size_t i = 0; i < settings_audio_devices_.size(); ++i) {
            const auto& d = settings_audio_devices_[i];
            std::wstring label = utf8_to_wide(d.name);
            if (d.is_default) label += L" [Predefinito]";
            SendMessageW(cb_audio, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
            if (!hs.audio_device_id.empty() && d.id == hs.audio_device_id) sel_idx = static_cast<int>(i + 1);
        }
        SendMessageW(cb_audio, CB_SETCURSEL, sel_idx, 0);
    }

    const std::string active = audio::active_output_device_name();
    const std::wstring active_txt = L"Attivo: " + utf8_to_wide(active.empty() ? "(in attesa avvio audio)" : active);
    SetDlgItemTextW(settings_hwnd_, kIdStaticAudioActive, active_txt.c_str());
    populating_settings_ = false;
}

void DesktopWindow::hide_settings_window() {
    if (settings_hwnd_) ShowWindow(settings_hwnd_, SW_HIDE);
    if (hwnd_) {
        if (active_window_mode_ == WindowMode::Fullscreen)
            SetWindowPos(hwnd_, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
        SetForegroundWindow(hwnd_);
        SetFocus(hwnd_);
    }
}

void DesktopWindow::toggle_settings_window() {
    if (!settings_hwnd_) create_settings_window();
    if (!settings_hwnd_) return;
    if (IsWindowVisible(settings_hwnd_)) {
        hide_settings_window();
    } else {
        desktop_input_clear_keys();
        if (active_window_mode_ == WindowMode::Fullscreen && hwnd_)
            SetWindowPos(hwnd_, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
        refresh_settings_controls();
        ShowWindow(settings_hwnd_, SW_SHOW);
        SetForegroundWindow(settings_hwnd_);
    }
}

void DesktopWindow::post_window_title(const std::wstring& title) {
    if (!hwnd_ || closed_.load(std::memory_order_relaxed)) return;
    {
        std::lock_guard<std::mutex> lk(title_mu_);
        if (pending_title_ == title) return;
        pending_title_ = title;
    }
    PostMessageW(hwnd_, kMsgUpdateTitle, 0, 0);
}

std::uint32_t DesktopWindow::query_monitor_hz() const {
    if (!hwnd_) return 60;
    HMONITOR mon = MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST);
    if (!mon) return 60;
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(mon, &mi)) return 60;
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (!EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm)) return 60;
    return dm.dmDisplayFrequency >= 24 ? static_cast<std::uint32_t>(dm.dmDisplayFrequency) : 60u;
}

void DesktopWindow::wait_until_ns(std::int64_t deadline_ns) {
    if (deadline_ns <= 0) return;
    std::int64_t now = steady_now_ns();
    std::int64_t rem = deadline_ns - now;
    if (rem <= 0) return;

    // Sleep in short bounded chunks (<= 4 ms) until ~2.5 ms before the target deadline using a
    // high-resolution Windows waitable timer, then spin briefly for <0.1 ms frametime variance.
    // Bounded chunks prevent a single Windows 11 scheduler/timer wake hiccup from overshooting the frame.
    constexpr std::int64_t kSpinMarginNs = 2'500'000;
    constexpr std::int64_t kMaxChunkNs = 4'000'000;
    while ((rem = deadline_ns - steady_now_ns()) > kSpinMarginNs + 500'000) {
        const std::int64_t sleep_ns = std::min(rem - kSpinMarginNs, kMaxChunkNs);
        if (pace_timer_) {
            LARGE_INTEGER due{};
            due.QuadPart = -std::max<LONGLONG>(1, sleep_ns / 100);
            if (SetWaitableTimer(pace_timer_, &due, 0, nullptr, nullptr, FALSE)) {
                WaitForSingleObject(pace_timer_, INFINITE);
            } else {
                std::this_thread::sleep_for(std::chrono::nanoseconds(sleep_ns));
            }
        } else {
            std::this_thread::sleep_for(std::chrono::nanoseconds(sleep_ns));
        }
    }
    while ((now = steady_now_ns()) < deadline_ns) {
        if (deadline_ns - now > 250'000) SwitchToThread();
        else YieldProcessor();
    }
}

bool DesktopWindow::create_hud_buffers() {
    if (!ctx_ || !ctx_->device) return false;
    for (std::uint32_t i = 0; i < kPresentSlots; ++i) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = HudBitmap::kByteSize;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateBuffer(ctx_->device, &bi, nullptr, &hud_buf_[i]) != VK_SUCCESS) {
            destroy_hud_buffers();
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx_->device, hud_buf_[i], &req);
        const std::uint32_t mt =
            ctx_->memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) {
            destroy_hud_buffers();
            return false;
        }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mt;
        if (vkAllocateMemory(ctx_->device, &ai, nullptr, &hud_mem_[i]) != VK_SUCCESS ||
            vkBindBufferMemory(ctx_->device, hud_buf_[i], hud_mem_[i], 0) != VK_SUCCESS ||
            vkMapMemory(ctx_->device, hud_mem_[i], 0, HudBitmap::kByteSize, 0, &hud_ptr_[i]) != VK_SUCCESS) {
            destroy_hud_buffers();
            return false;
        }
        std::memset(hud_ptr_[i], 0, HudBitmap::kByteSize);
        hud_slot_gen_[i] = 0;
    }
    return true;
}

void DesktopWindow::destroy_hud_buffers() {
    if (!ctx_ || !ctx_->device) return;
    for (std::uint32_t i = 0; i < kPresentSlots; ++i) {
        if (hud_ptr_[i] && hud_mem_[i]) vkUnmapMemory(ctx_->device, hud_mem_[i]);
        if (hud_buf_[i]) vkDestroyBuffer(ctx_->device, hud_buf_[i], nullptr);
        if (hud_mem_[i]) vkFreeMemory(ctx_->device, hud_mem_[i], nullptr);
        hud_buf_[i] = VK_NULL_HANDLE;
        hud_mem_[i] = VK_NULL_HANDLE;
        hud_ptr_[i] = nullptr;
        hud_slot_gen_[i] = 0;
    }
}

bool DesktopWindow::create_post_resources() {
    if (!ctx_ || !ctx_->device || format_ == VK_FORMAT_UNDEFINED) return false;
    if (post_pipe_fxaa_ != VK_NULL_HANDLE && post_pipe_format_ == format_) return true;

    if (post_pipe_fxaa_ != VK_NULL_HANDLE) {
        {
            std::lock_guard<std::mutex> qlk(queue_mutex());
            vkDeviceWaitIdle(ctx_->device);
        }
        if (post_pipe_fxaa_) vkDestroyPipeline(ctx_->device, post_pipe_fxaa_, nullptr);
        if (post_pipe_rcas_) vkDestroyPipeline(ctx_->device, post_pipe_rcas_, nullptr);
        post_pipe_fxaa_ = VK_NULL_HANDLE;
        post_pipe_rcas_ = VK_NULL_HANDLE;
    }

    if (!post_sampler_) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.minLod = 0.f;
        sci.maxLod = 0.f;
        if (vkCreateSampler(ctx_->device, &sci, nullptr, &post_sampler_) != VK_SUCCESS) return false;
    }

    if (!post_dsl_) {
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dsli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dsli.bindingCount = 1;
        dsli.pBindings = &binding;
        if (vkCreateDescriptorSetLayout(ctx_->device, &dsli, nullptr, &post_dsl_) != VK_SUCCESS) return false;
    }

    if (!post_pipe_layout_) {
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PresentPushConstants);
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &post_dsl_;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(ctx_->device, &pli, nullptr, &post_pipe_layout_) != VK_SUCCESS) return false;
    }

    if (!post_desc_pool_) {
        VkDescriptorPoolSize pool_sz{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kPresentSlots * 2};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = kPresentSlots * 2;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &pool_sz;
        if (vkCreateDescriptorPool(ctx_->device, &dpi, nullptr, &post_desc_pool_) != VK_SUCCESS) return false;
        VkDescriptorSetLayout layouts[kPresentSlots * 2];
        std::fill(std::begin(layouts), std::end(layouts), post_dsl_);
        VkDescriptorSet sets[kPresentSlots * 2]{};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = post_desc_pool_;
        dsai.descriptorSetCount = kPresentSlots * 2;
        dsai.pSetLayouts = layouts;
        if (vkAllocateDescriptorSets(ctx_->device, &dsai, sets) != VK_SUCCESS) return false;
        for (std::uint32_t i = 0; i < kPresentSlots; ++i) {
            post_ds_pass1_[i] = sets[i];
            post_ds_pass2_[i] = sets[kPresentSlots + i];
        }
    }

    auto make_shader = [&](const std::uint32_t* words, std::size_t count) -> VkShaderModule {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = count * sizeof(std::uint32_t);
        smci.pCode = words;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(ctx_->device, &smci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
        return mod;
    };
    auto make_pipe = [&](VkShaderModule vs, VkShaderModule fs, VkFormat color_fmt) -> VkPipeline {
        if (!vs || !fs) return VK_NULL_HANDLE;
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
        gp.layout = post_pipe_layout_;
        VkPipeline p = VK_NULL_HANDLE;
        if (vkCreateGraphicsPipelines(ctx_->device, ctx_->pipeline_cache, 1, &gp, nullptr, &p) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return p;
    };

    const VkShaderModule vs = make_shader(kPresentVertSpv, kPresentVertSpvCount);
    const VkShaderModule fs_fxaa = make_shader(kPresentFxaaFragSpv, kPresentFxaaFragSpvCount);
    const VkShaderModule fs_rcas = make_shader(kPresentFsrRcasFragSpv, kPresentFsrRcasFragSpvCount);
    const VkShaderModule fs_easu =
        (post_pipe_easu_ == VK_NULL_HANDLE) ? make_shader(kPresentFsrEasuFragSpv, kPresentFsrEasuFragSpvCount) : VK_NULL_HANDLE;

    post_pipe_fxaa_ = make_pipe(vs, fs_fxaa, format_);
    post_pipe_rcas_ = make_pipe(vs, fs_rcas, format_);
    if (post_pipe_easu_ == VK_NULL_HANDLE) post_pipe_easu_ = make_pipe(vs, fs_easu, VK_FORMAT_R8G8B8A8_UNORM);
    post_pipe_format_ = format_;

    if (vs) vkDestroyShaderModule(ctx_->device, vs, nullptr);
    if (fs_fxaa) vkDestroyShaderModule(ctx_->device, fs_fxaa, nullptr);
    if (fs_rcas) vkDestroyShaderModule(ctx_->device, fs_rcas, nullptr);
    if (fs_easu) vkDestroyShaderModule(ctx_->device, fs_easu, nullptr);

    return post_pipe_fxaa_ != VK_NULL_HANDLE && post_pipe_easu_ != VK_NULL_HANDLE && post_pipe_rcas_ != VK_NULL_HANDLE;
}

void DesktopWindow::destroy_post_resources() {
    if (!ctx_ || !ctx_->device) return;
    if (post_pipe_fxaa_) vkDestroyPipeline(ctx_->device, post_pipe_fxaa_, nullptr);
    if (post_pipe_easu_) vkDestroyPipeline(ctx_->device, post_pipe_easu_, nullptr);
    if (post_pipe_rcas_) vkDestroyPipeline(ctx_->device, post_pipe_rcas_, nullptr);
    if (post_desc_pool_) vkDestroyDescriptorPool(ctx_->device, post_desc_pool_, nullptr);
    if (post_pipe_layout_) vkDestroyPipelineLayout(ctx_->device, post_pipe_layout_, nullptr);
    if (post_dsl_) vkDestroyDescriptorSetLayout(ctx_->device, post_dsl_, nullptr);
    if (post_sampler_) vkDestroySampler(ctx_->device, post_sampler_, nullptr);
    post_pipe_fxaa_ = VK_NULL_HANDLE;
    post_pipe_easu_ = VK_NULL_HANDLE;
    post_pipe_rcas_ = VK_NULL_HANDLE;
    post_desc_pool_ = VK_NULL_HANDLE;
    post_pipe_layout_ = VK_NULL_HANDLE;
    post_dsl_ = VK_NULL_HANDLE;
    post_sampler_ = VK_NULL_HANDLE;
    post_pipe_format_ = VK_FORMAT_UNDEFINED;
    std::fill(std::begin(post_ds_pass1_), std::end(post_ds_pass1_), VK_NULL_HANDLE);
    std::fill(std::begin(post_ds_pass2_), std::end(post_ds_pass2_), VK_NULL_HANDLE);
}

bool DesktopWindow::ensure_fsr_intermediate(std::uint32_t w, std::uint32_t h) {
    if (!ctx_ || !ctx_->device || w == 0 || h == 0) return false;
    if (fsr_w_ == w && fsr_h_ == h && fsr_img_[0] != VK_NULL_HANDLE) return true;
    {
        std::lock_guard<std::mutex> qlk(queue_mutex());
        vkDeviceWaitIdle(ctx_->device);
    }
    destroy_fsr_intermediate();
    for (std::uint32_t i = 0; i < kPresentSlots; ++i) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {w, h, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ctx_->device, &ii, nullptr, &fsr_img_[i]) != VK_SUCCESS) {
            destroy_fsr_intermediate();
            return false;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx_->device, fsr_img_[i], &req);
        const std::uint32_t mt = ctx_->memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mt;
        if (mt == UINT32_MAX || vkAllocateMemory(ctx_->device, &ai, nullptr, &fsr_mem_[i]) != VK_SUCCESS ||
            vkBindImageMemory(ctx_->device, fsr_img_[i], fsr_mem_[i], 0) != VK_SUCCESS) {
            destroy_fsr_intermediate();
            return false;
        }
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = fsr_img_[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(ctx_->device, &vi, nullptr, &fsr_view_[i]) != VK_SUCCESS) {
            destroy_fsr_intermediate();
            return false;
        }
    }
    fsr_w_ = w;
    fsr_h_ = h;
    return true;
}

void DesktopWindow::destroy_fsr_intermediate() {
    if (!ctx_ || !ctx_->device) return;
    for (std::uint32_t i = 0; i < kPresentSlots; ++i) {
        if (fsr_view_[i]) vkDestroyImageView(ctx_->device, fsr_view_[i], nullptr);
        if (fsr_img_[i]) vkDestroyImage(ctx_->device, fsr_img_[i], nullptr);
        if (fsr_mem_[i]) vkFreeMemory(ctx_->device, fsr_mem_[i], nullptr);
        fsr_view_[i] = VK_NULL_HANDLE;
        fsr_img_[i] = VK_NULL_HANDLE;
        fsr_mem_[i] = VK_NULL_HANDLE;
    }
    fsr_w_ = 0;
    fsr_h_ = 0;
}

DesktopWindow::~DesktopWindow() {
    if (hwnd_) PostMessageW(hwnd_, WM_CLOSE, 0, 0);
    if (msg_thread_.joinable()) msg_thread_.join();
    if (pace_timer_) {
        CloseHandle(pace_timer_);
        pace_timer_ = nullptr;
    }
    if (!ctx_) return;
    {
        std::lock_guard<std::mutex> qlk(queue_mutex());
        vkDeviceWaitIdle(ctx_->device);
    }
    destroy_fsr_intermediate();
    destroy_post_resources();
    destroy_hud_buffers();
    destroy_swapchain();
    if (ctx_->device && ctx_->pool) vkFreeCommandBuffers(ctx_->device, ctx_->pool, kPresentSlots, cb_);
    for (VkSemaphore s : acquired_)
        if (s) vkDestroySemaphore(ctx_->device, s, nullptr);
    for (VkSemaphore s : rendered_)
        if (s) vkDestroySemaphore(ctx_->device, s, nullptr);
    for (VkFence f : done_)
        if (f) vkDestroyFence(ctx_->device, f, nullptr);
    if (surface_) vkDestroySurfaceKHR(ctx_->instance, surface_, nullptr);
}

bool DesktopWindow::create(Context& ctx, std::uint32_t width, std::uint32_t height, std::string& error) {
    ctx_ = &ctx;
    pace_timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */,
                                         TIMER_ALL_ACCESS);
    using SetProcessDpiAwarenessContextFn = BOOL(WINAPI*)(HANDLE);
    if (HMODULE u32 = GetModuleHandleW(L"user32.dll")) {
        if (auto* set_dpi = reinterpret_cast<SetProcessDpiAwarenessContextFn>(
                reinterpret_cast<void*>(GetProcAddress(u32, "SetProcessDpiAwarenessContext"))))
            set_dpi(reinterpret_cast<HANDLE>(static_cast<std::intptr_t>(-4)));  // PER_MONITOR_AWARE_V2
    }
    std::uint32_t win_w = width, win_h = height;
    RECT wa{};
    const bool has_wa = SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0) != FALSE;
    if (has_wa) {
        const std::uint32_t max_w = static_cast<std::uint32_t>((wa.right - wa.left) * 0.9);
        const std::uint32_t max_h = static_cast<std::uint32_t>((wa.bottom - wa.top) * 0.9);
        if (win_w > max_w || win_h > max_h) {
            const double scale = std::min(static_cast<double>(max_w) / win_w, static_cast<double>(max_h) / win_h);
            win_w = std::max<std::uint32_t>(320u, static_cast<std::uint32_t>(std::lround(win_w * scale)));
            win_h = std::max<std::uint32_t>(180u, static_cast<std::uint32_t>(std::lround(win_h * scale)));
        }
    }

    const HINSTANCE inst = GetModuleHandleW(nullptr);
    std::promise<HWND> ready;
    std::future<HWND> fut = ready.get_future();
    msg_thread_ = std::thread([this, inst, win_w, win_h, has_wa, wa, p = std::move(ready)]() mutable {
        WNDCLASSEXW wc{sizeof wc};
        wc.lpfnWndProc = DesktopWindowAccess::wnd_proc;
        wc.hInstance = inst;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.lpszClassName = L"arms-vr";
        RegisterClassExW(&wc);
        RECT r{0, 0, static_cast<LONG>(win_w), static_cast<LONG>(win_h)};
        AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
        const int outer_w = r.right - r.left, outer_h = r.bottom - r.top;
        int pos_x = CW_USEDEFAULT, pos_y = CW_USEDEFAULT;
        if (has_wa && wa.right > wa.left && wa.bottom > wa.top) {
            pos_x = std::max<int>(wa.left, wa.left + ((wa.right - wa.left) - outer_w) / 2);
            pos_y = std::max<int>(wa.top, wa.top + ((wa.bottom - wa.top) - outer_h) / 2);
        }
        windowed_rect_ = {pos_x == CW_USEDEFAULT ? 64 : pos_x, pos_y == CW_USEDEFAULT ? 64 : pos_y,
                          (pos_x == CW_USEDEFAULT ? 64 : pos_x) + outer_w,
                          (pos_y == CW_USEDEFAULT ? 64 : pos_y) + outer_h};
        has_windowed_rect_ = true;
        const WindowMode init_mode = host_window_mode();
        HWND h = CreateWindowExW(0, L"arms-vr", L"ARMS (arms-vr)", WS_OVERLAPPEDWINDOW, pos_x, pos_y,
                                 outer_w, outer_h, nullptr, nullptr, inst, this);
        hwnd_ = h;
        if (h) {
            if (init_mode != WindowMode::Windowed) {
                active_window_mode_ = WindowMode::Windowed;
                apply_window_mode(init_mode);
            } else {
                active_window_mode_ = WindowMode::Windowed;
                ShowWindow(h, SW_SHOW);
            }
            SetForegroundWindow(h);
            SetFocus(h);
        }
        p.set_value(h);
        if (!h) return;
        MSG msg;
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            if (msg.message == WM_KEYDOWN && msg.wParam == VK_F1 && (msg.lParam & (1LL << 30)) == 0) {
                toggle_settings_window();
                continue;
            }
            if (settings_hwnd_ && IsWindowVisible(settings_hwnd_) && IsDialogMessageW(settings_hwnd_, &msg)) continue;
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    });
    hwnd_ = fut.get();
    if (!hwnd_) {
        if (msg_thread_.joinable()) msg_thread_.join();
        return error = "CreateWindowEx failed", false;
    }

    VkWin32SurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    sci.hinstance = inst;
    sci.hwnd = hwnd_;
    if (vkCreateWin32SurfaceKHR(ctx.instance, &sci, nullptr, &surface_) != VK_SUCCESS)
        return error = "vkCreateWin32SurfaceKHR failed", false;
    VkBool32 ok = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(ctx.physical, ctx.queue_family, surface_, &ok);
    if (!ok) return error = "the graphics queue cannot present to this window", false;

    VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = ctx.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = kPresentSlots;
    if (vkAllocateCommandBuffers(ctx.device, &ai, cb_) != VK_SUCCESS)
        return error = "cannot create present command buffers", false;
    for (std::uint32_t i = 0; i < kPresentSlots; ++i) {
        if (vkCreateSemaphore(ctx.device, &semi, nullptr, &acquired_[i]) != VK_SUCCESS ||
            vkCreateFence(ctx.device, &fi, nullptr, &done_[i]) != VK_SUCCESS)
            return error = "cannot create present synchronisation objects", false;
    }
    for (VkSemaphore& s : rendered_)
        if (vkCreateSemaphore(ctx.device, &semi, nullptr, &s) != VK_SUCCESS)
            return error = "cannot create present semaphore", false;
    create_hud_buffers();
    return create_swapchain(error);
}

bool DesktopWindow::create_swapchain(std::string& error) {
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx_->physical, surface_, &caps);
    std::uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx_->physical, surface_, &nf, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(nf);
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx_->physical, surface_, &nf, formats.data());
    if (formats.empty()) return error = "surface has no formats", false;
    VkSurfaceFormatKHR chosen = formats[0];
    for (const auto& f : formats)
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM) chosen = f;
    format_ = chosen.format;
    if (caps.currentExtent.width != UINT32_MAX) {
        extent_ = caps.currentExtent;
    } else {
        RECT cr{};
        GetClientRect(hwnd_, &cr);
        const std::uint32_t cw = static_cast<std::uint32_t>(std::max<LONG>(0, cr.right - cr.left));
        const std::uint32_t ch = static_cast<std::uint32_t>(std::max<LONG>(0, cr.bottom - cr.top));
        extent_.width = std::clamp(cw, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent_.height = std::clamp(ch, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent_.width == 0 || extent_.height == 0) return true;  // minimised: no swapchain until restored

    std::uint32_t npm = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx_->physical, surface_, &npm, nullptr);
    std::vector<VkPresentModeKHR> modes(npm);
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx_->physical, surface_, &npm, modes.data());
    bool has_mailbox = false, has_immediate = false;
    for (VkPresentModeKHR m : modes) {
        if (m == VK_PRESENT_MODE_MAILBOX_KHR) has_mailbox = true;
        if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) has_immediate = true;
    }
    has_mailbox_ = has_mailbox;
    has_immediate_ = has_immediate;

    const PresentModePref pref = host_present_mode_pref();
    const TargetFps tfps = host_target_fps();
    const std::uint32_t thz = target_fps_hz(tfps);
    const bool vr_mirror = vr_mirror_mode_.load(std::memory_order_relaxed);
    monitor_hz_ = query_monitor_hz();
    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    if ((vr_mirror || pref != PresentModePref::Fifo) && has_mailbox) {
        present_mode = VK_PRESENT_MODE_MAILBOX_KHR;
    } else if (has_immediate && (vr_mirror || (pref == PresentModePref::Auto && (thz == 0 || thz > monitor_hz_)))) {
        present_mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    }
    active_present_mode_ = present_mode;
    created_present_pref_ = pref;
    last_target_fps_ = tfps;

    const std::uint32_t max_imgs = caps.maxImageCount ? std::min<std::uint32_t>(caps.maxImageCount, 8u) : 8u;
    const std::uint32_t want_imgs =
        (present_mode == VK_PRESENT_MODE_MAILBOX_KHR) ? std::max<std::uint32_t>(4u, caps.minImageCount + 2) : (caps.minImageCount + 1);

    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = std::clamp<std::uint32_t>(want_imgs, caps.minImageCount, max_imgs);
    ci.imageFormat = chosen.format;
    ci.imageColorSpace = chosen.colorSpace;
    ci.imageExtent = extent_;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    ci.presentMode = present_mode;
    ci.clipped = VK_TRUE;
    if (vkCreateSwapchainKHR(ctx_->device, &ci, nullptr, &swapchain_) != VK_SUCCESS)
        return error = "vkCreateSwapchainKHR failed", false;
    image_count_ = 8;
    vkGetSwapchainImagesKHR(ctx_->device, swapchain_, &image_count_, images_);
    for (std::uint32_t i = 0; i < image_count_ && i < 8u; ++i) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = images_[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format_;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(ctx_->device, &vi, nullptr, &image_views_[i]) != VK_SUCCESS)
            return error = "vkCreateImageView for swapchain failed", false;
    }
    std::fill(std::begin(hud_slot_gen_), std::end(hud_slot_gen_), 0);
    pacer_.reset();
    fps_tracker_.reset();
    std::fprintf(stderr, "[arms-vr] swapchain: %ux%u, %u images, present=%s (monitor %u Hz, target FPS=%s, sim 60 Hz)\n",
                 extent_.width, extent_.height, image_count_, present_mode_name(present_mode), monitor_hz_,
                 target_fps_to_string(tfps));
    return true;
}

void DesktopWindow::destroy_swapchain() {
    for (VkImageView& v : image_views_) {
        if (v) vkDestroyImageView(ctx_->device, v, nullptr);
        v = VK_NULL_HANDLE;
    }
    if (swapchain_) vkDestroySwapchainKHR(ctx_->device, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
    image_count_ = 0;
    has_vr_mirror_slot_ = false;
    std::fill(std::begin(image_fences_), std::end(image_fences_), VK_NULL_HANDLE);
}

bool DesktopWindow::present(VkImage src, VkExtent2D size, VkRect2D crop, VkImageLayout layout, VkImageView src_view) {
    if (closed_.load(std::memory_order_relaxed)) return false;
    const bool is_vr_mirror = vr_mirror_mode_.load(std::memory_order_relaxed);
    if (IsIconic(hwnd_)) {
        pacer_.reset();
        fps_tracker_.reset();
        return true;
    }
    static const bool prof = [] {
        const char* v = std::getenv("ARMSVR_NVN_PROFILE");
        return v && *v == '1';
    }();
    const std::int64_t enter_ns = (prof || is_vr_mirror) ? steady_now_ns() : 0;
    if (is_vr_mirror) {
        // Decimate the desktop mirror to <= 30 Hz in VR so DWM presentation never adds GPU/CPU pressure
        // or stalls the 90 Hz OpenXR Presentation Thread during heavy combat.
        constexpr std::int64_t kVrMirrorMinIntervalNs = 33'000'000LL;
        if (last_vr_mirror_ns_ > 0 && (enter_ns - last_vr_mirror_ns_) < kVrMirrorMinIntervalNs) return true;
        if (has_vr_mirror_slot_ && swapchain_ &&
            vkGetFenceStatus(ctx_->device, done_[last_vr_mirror_slot_]) != VK_SUCCESS) {
            return true;  // Previous mirror blit still in flight; skip without blocking OpenXR.
        }
    }
    std::string error;
    const PresentModePref cur_pref = host_present_mode_pref();
    const TargetFps cur_tfps = host_target_fps();
    bool need_recreate = !is_vr_mirror && (cur_pref != created_present_pref_);
    if (cur_tfps != last_target_fps_) {
        last_target_fps_ = cur_tfps;
        pacer_.reset();
        fps_tracker_.reset();
        if (!is_vr_mirror && cur_pref == PresentModePref::Auto && !has_mailbox_ && has_immediate_) {
            const std::uint32_t thz = target_fps_hz(cur_tfps);
            const VkPresentModeKHR want_pm =
                (thz == 0 || thz > monitor_hz_) ? VK_PRESENT_MODE_IMMEDIATE_KHR : VK_PRESENT_MODE_FIFO_KHR;
            if (want_pm != active_present_mode_) need_recreate = true;
        }
    }
    if (resized_.exchange(false, std::memory_order_relaxed) && swapchain_ && !need_recreate) {
        RECT cr{};
        if (GetClientRect(hwnd_, &cr)) {
            const std::uint32_t cw = static_cast<std::uint32_t>(std::max<LONG>(0, cr.right - cr.left));
            const std::uint32_t ch = static_cast<std::uint32_t>(std::max<LONG>(0, cr.bottom - cr.top));
            if (cw != extent_.width || ch != extent_.height) need_recreate = true;
        } else {
            need_recreate = true;
        }
    }
    if (need_recreate && swapchain_) {
        {
            std::lock_guard<std::mutex> qlk(queue_mutex());
            vkDeviceWaitIdle(ctx_->device);
        }
        destroy_swapchain();
    }
    if (!swapchain_ && !create_swapchain(error)) return false;
    if (!swapchain_) return true;  // minimised

    const std::uint32_t s = frame_slot_;
    std::uint32_t index = 0;
    VkResult r = VK_SUCCESS;
    if (is_vr_mirror) {
        // Strictly non-blocking acquire in VR mirror mode: at most one mirror frame is ever in flight
        // (verified idle above), so if the slot fence or desktop swapchain is not immediately ready we
        // simply drop the mirror frame without ever stalling OpenXR.
        if (vkGetFenceStatus(ctx_->device, done_[s]) != VK_SUCCESS) return true;
        r = vkAcquireNextImageKHR(ctx_->device, swapchain_, 0, acquired_[s], VK_NULL_HANDLE, &index);
        if (r == VK_TIMEOUT || r == VK_NOT_READY) return true;
    } else {
        // Release nvn_mutex() while waiting on the desktop swapchain fence/image so guest threads
        // recording NVN commands are never stalled behind DWM/swapchain synchronization.
        struct WaitUnlockGuard {
            std::mutex* m = nullptr;
            explicit WaitUnlockGuard(std::mutex* mu) : m(mu) {
                if (m) m->unlock();
            }
            ~WaitUnlockGuard() {
                if (m) m->lock();
            }
        } wait_ulk(wait_unlock_mu_);
        vkWaitForFences(ctx_->device, 1, &done_[s], VK_TRUE, UINT64_MAX);
        r = vkAcquireNextImageKHR(ctx_->device, swapchain_, UINT64_MAX, acquired_[s], VK_NULL_HANDLE, &index);
        if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && index < 8 && image_fences_[index] != VK_NULL_HANDLE &&
            image_fences_[index] != done_[s]) {
            vkWaitForFences(ctx_->device, 1, &image_fences_[index], VK_TRUE, UINT64_MAX);
        }
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {  // resized: rebuild and skip this frame
        {
            std::lock_guard<std::mutex> qlk(queue_mutex());
            vkDeviceWaitIdle(ctx_->device);
        }
        destroy_swapchain();
        return create_swapchain(error);
    }
    if ((r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) || index >= 8) return false;
    image_fences_[index] = done_[s];
    vkResetFences(ctx_->device, 1, &done_[s]);

    const bool show_fps = host_show_fps();
    bool hud_bgra = true;
    const bool draw_hud =
        show_fps && format_is_hud_compatible(format_, hud_bgra) && hud_buf_[s] != VK_NULL_HANDLE &&
        hud_ptr_[s] != nullptr &&
        extent_.width >= static_cast<std::uint32_t>(HudBitmap::kMarginX) + HudBitmap::kWidth &&
        extent_.height >= static_cast<std::uint32_t>(HudBitmap::kMarginY) + HudBitmap::kHeight;
    if (draw_hud && hud_slot_gen_[s] != hud_gen_) {
        HudBitmap::render(static_cast<std::uint8_t*>(hud_ptr_[s]), hud_text_, hud_fps_, hud_bgra);
        hud_slot_gen_[s] = hud_gen_;
    }

    const std::int32_t sw = static_cast<std::int32_t>(size.width), sh = static_cast<std::int32_t>(size.height);
    std::int32_t cx = std::clamp<std::int32_t>(crop.offset.x, 0, sw);
    std::int32_t cy = std::clamp<std::int32_t>(crop.offset.y, 0, sh);
    std::int32_t cw = std::clamp<std::int32_t>(static_cast<std::int32_t>(crop.extent.width), 0, sw - cx);
    std::int32_t ch = std::clamp<std::int32_t>(static_cast<std::int32_t>(crop.extent.height), 0, sh - cy);
    if (cw <= 0 || ch <= 0) cx = 0, cy = 0, cw = sw, ch = sh;

    const std::int32_t ew = static_cast<std::int32_t>(extent_.width), eh = static_cast<std::int32_t>(extent_.height);
    std::int32_t dst_x = 0, dst_y = 0, dst_w = ew, dst_h = eh;
    if (static_cast<std::int64_t>(ew) * ch > static_cast<std::int64_t>(eh) * cw) {
        dst_w = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(static_cast<double>(eh) * cw / ch)), 1, ew);
        dst_x = (ew - dst_w) / 2;
    } else if (static_cast<std::int64_t>(ew) * ch < static_cast<std::int64_t>(eh) * cw) {
        dst_h = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(static_cast<double>(ew) * ch / cw)), 1, eh);
        dst_y = (eh - dst_h) / 2;
    }

    const PostProcessMode post_mode = is_vr_mirror ? PostProcessMode::Off : host_post_process();
    bool use_post = (post_mode != PostProcessMode::Off && src_view != VK_NULL_HANDLE && image_views_[index] != VK_NULL_HANDLE &&
                     dst_w > 0 && dst_h > 0 && create_post_resources());
    if (use_post && post_mode == PostProcessMode::Fsr1) {
        if (!ensure_fsr_intermediate(static_cast<std::uint32_t>(dst_w), static_cast<std::uint32_t>(dst_h)))
            use_post = false;
    }

    VkCommandBuffer cb = cb_[s];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);

    if (use_post) {
        VkDescriptorImageInfo di1{post_sampler_, src_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet writes[2]{};
        std::uint32_t nw = 1;
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, post_ds_pass1_[s], 0, 0, 1,
                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di1, nullptr, nullptr};
        VkDescriptorImageInfo di2{};
        if (post_mode == PostProcessMode::Fsr1) {
            di2 = {post_sampler_, fsr_view_[s], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, post_ds_pass2_[s], 0, 0, 1,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &di2, nullptr, nullptr};
            nw = 2;
        }
        vkUpdateDescriptorSets(ctx_->device, nw, writes, 0, nullptr);

        transition_image(cb, src, layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

        const PresentPushConstants push{static_cast<float>(size.width), static_cast<float>(size.height),
                                        static_cast<float>(cx),         static_cast<float>(cy),
                                        static_cast<float>(cw),         static_cast<float>(ch),
                                        static_cast<float>(dst_w),      static_cast<float>(dst_h)};

        if (post_mode == PostProcessMode::Fsr1) {
            const VkExtent2D fsr_ext{static_cast<std::uint32_t>(dst_w), static_cast<std::uint32_t>(dst_h)};
            transition_image(cb, fsr_img_[s], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            att.imageView = fsr_view_[s];
            att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, fsr_ext};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &att;
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, post_pipe_easu_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, post_pipe_layout_, 0, 1, &post_ds_pass1_[s], 0,
                                    nullptr);
            vkCmdPushConstants(cb, post_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
            const VkViewport vp{0.f, 0.f, static_cast<float>(dst_w), static_cast<float>(dst_h), 0.f, 1.f};
            const VkRect2D sc{{0, 0}, fsr_ext};
            vkCmdSetViewport(cb, 0, 1, &vp);
            vkCmdSetScissor(cb, 0, 1, &sc);
            vkCmdDraw(cb, 3, 1, 0, 0);
            vkCmdEndRendering(cb);
            transition_image(cb, fsr_img_[s], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
        }

        transition_image(cb, images_[index], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        VkRenderingAttachmentInfo out_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        out_att.imageView = image_views_[index];
        out_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        out_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        out_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        out_att.clearValue.color = {{0.f, 0.f, 0.f, 1.f}};
        VkRenderingInfo out_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        out_ri.renderArea = {{0, 0}, extent_};
        out_ri.layerCount = 1;
        out_ri.colorAttachmentCount = 1;
        out_ri.pColorAttachments = &out_att;
        vkCmdBeginRendering(cb, &out_ri);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          post_mode == PostProcessMode::Fsr1 ? post_pipe_rcas_ : post_pipe_fxaa_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, post_pipe_layout_, 0, 1,
                                post_mode == PostProcessMode::Fsr1 ? &post_ds_pass2_[s] : &post_ds_pass1_[s], 0, nullptr);
        vkCmdPushConstants(cb, post_pipe_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        const VkViewport out_vp{static_cast<float>(dst_x), static_cast<float>(dst_y), static_cast<float>(dst_w),
                                static_cast<float>(dst_h), 0.f, 1.f};
        const VkRect2D out_sc{{dst_x, dst_y}, {static_cast<std::uint32_t>(dst_w), static_cast<std::uint32_t>(dst_h)}};
        vkCmdSetViewport(cb, 0, 1, &out_vp);
        vkCmdSetScissor(cb, 0, 1, &out_sc);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRendering(cb);

        if (draw_hud) {
            transition_image(cb, images_[index], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageOffset = {HudBitmap::kMarginX, HudBitmap::kMarginY, 0};
            bic.imageExtent = {HudBitmap::kWidth, HudBitmap::kHeight, 1};
            vkCmdCopyBufferToImage(cb, hud_buf_[s], images_[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            transition_image(cb, images_[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
        } else {
            transition_image(cb, images_[index], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
        }
        transition_image(cb, src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, layout, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    } else {
        barrier(cb, images_[index], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        barrier(cb, src, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        if (dst_x != 0 || dst_y != 0 || dst_w != ew || dst_h != eh) {
            const VkClearColorValue black{{0.f, 0.f, 0.f, 1.f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cb, images_[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0,
                                 nullptr);
        }
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[0] = {cx, cy, 0};
        blit.srcOffsets[1] = {cx + cw, cy + ch, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[0] = {dst_x, dst_y, 0};
        blit.dstOffsets[1] = {dst_x + dst_w, dst_y + dst_h, 1};
        vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, images_[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                       &blit, VK_FILTER_LINEAR);
        if (draw_hud) {
            VkMemoryBarrier hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            hmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            hmb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &hmb, 0, nullptr, 0,
                                 nullptr);
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageOffset = {HudBitmap::kMarginX, HudBitmap::kMarginY, 0};
            bic.imageExtent = {HudBitmap::kWidth, HudBitmap::kHeight, 1};
            vkCmdCopyBufferToImage(cb, hud_buf_[s], images_[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        }
        barrier(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout);
        barrier(cb, images_[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    }
    vkEndCommandBuffer(cb);

    const VkPipelineStageFlags wait_stage =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &acquired_[s];
    si.pWaitDstStageMask = &wait_stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &rendered_[index];
    {
        std::lock_guard<std::mutex> qlk(queue_mutex());
        if (vkQueueSubmit(ctx_->queue, 1, &si, done_[s]) != VK_SUCCESS) return false;
    }
    if (is_vr_mirror) {
        last_vr_mirror_ns_ = enter_ns;
        last_vr_mirror_slot_ = s;
        has_vr_mirror_slot_ = true;
    }
    frame_slot_ = (frame_slot_ + 1) % kPresentSlots;

    // Release nvn_mutex() before pacing wait and vkQueuePresentKHR so guest threads can record/submit
    // concurrently; re-locked automatically when present() returns.
    struct UnlockGuard {
        std::mutex* m = nullptr;
        explicit UnlockGuard(std::mutex* mu) : m(mu) {
            if (m) m->unlock();
        }
        ~UnlockGuard() {
            if (m) m->lock();
        }
    } unlock_guard(wait_unlock_mu_);

    const std::int64_t wait_start_ns = prof ? steady_now_ns() : 0;

    // Raise Presentation Thread priority once so Windows DWM / background tasks do not preempt
    // frame pacing or swapchain submission on desktop.
    if (!is_vr_mirror) {
        static thread_local bool prio_boosted = false;
        if (!prio_boosted) {
            prio_boosted = true;
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }

    // Presentation pacing for the selected target FPS (60/90/120/144/240/Unlocked).
    // In VR mirror mode OpenXR xrWaitFrame paces the headset at native Quest refresh rate, so skip desktop pacing.
    const std::uint32_t interval = std::clamp<std::uint32_t>(present_interval_.load(std::memory_order_relaxed), 1u, 4u);
    const std::uint32_t target_hz = target_fps_hz(cur_tfps);
    std::int64_t target_period_ns = 0;
    if (!is_vr_mirror && target_hz > 0) {
        const bool native_fifo_match =
            (active_present_mode_ == VK_PRESENT_MODE_FIFO_KHR && interval == 1 &&
             monitor_hz_ + 2u >= target_hz && monitor_hz_ <= target_hz + 2u);
        if (!native_fifo_match) {
            if (target_hz == 60u && interval > 1u) {
                target_period_ns = (1'000'000'000LL * static_cast<std::int64_t>(interval) + 30) / 60;
            } else {
                target_period_ns = (1'000'000'000LL + static_cast<std::int64_t>(target_hz) / 2) /
                                   static_cast<std::int64_t>(target_hz);
            }
        }
    }
    if (closed_.load(std::memory_order_relaxed)) return false;
    if (!swapchain_) return true;

    // Submit vkQueuePresentKHR BEFORE the software pacing sleep:
    //  1. The GPU synchronizes via rendered_[index], so DWM receives the frame immediately (~14 ms lower latency).
    //  2. Any 1-3 ms Windows DWM vkQueuePresentKHR jitter in MAILBOX/IMMEDIATE mode is absorbed inside
    //     wait_until_ns() instead of pushing the frame past its 16.67 ms deadline and causing 19 ms / 14 ms judder.
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &rendered_[index];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &index;
    const std::int64_t qlock_start_ns = prof ? steady_now_ns() : 0;
    std::int64_t pres_start_ns = 0;
    {
        std::lock_guard<std::mutex> qlk(queue_mutex());
        pres_start_ns = prof ? steady_now_ns() : 0;
        r = vkQueuePresentKHR(ctx_->queue, &pi);
    }
    const std::int64_t pres_done_ns = steady_now_ns();

    if (target_period_ns > 0) {
        const std::int64_t deadline = pacer_.begin_wait(pres_done_ns, target_period_ns);
        if (deadline > 0) wait_until_ns(deadline);
    }

    const std::int64_t presented_ns = steady_now_ns();
    if (!is_vr_mirror) notify_display_vsync(presented_ns);
    pacer_.end_wait(presented_ns, target_period_ns);
    fps_tracker_.record(presented_ns);
    if (prof) {
        static std::uint64_t prof_presents = 0;
        static std::int64_t last_prof_present_ns = 0;
        static int spike_logs_600 = 0;
        static int minor_spikes_700 = 0;
        static int major_spikes_700 = 0;
        static std::uint64_t w64_n = 0;
        static double w64_dt = 0.0, w64_gap = 0.0, w64_acq = 0.0, w64_wait = 0.0, w64_qlk = 0.0, w64_pres = 0.0;
        ++prof_presents;
        if (prof_presents % 300 == 237) {
            w64_n = 0;
            w64_dt = w64_gap = w64_acq = w64_wait = w64_qlk = w64_pres = 0.0;
        }
        if (last_prof_present_ns > 0) {
            const double dt_ms = static_cast<double>(presented_ns - last_prof_present_ns) / 1e6;
            const double gap_ms = static_cast<double>(enter_ns - last_prof_present_ns) / 1e6;
            const double acq_ms = static_cast<double>(wait_start_ns - enter_ns) / 1e6;
            const double wait_ms = static_cast<double>(presented_ns - pres_done_ns) / 1e6;
            const double qlk_ms = static_cast<double>(pres_start_ns - qlock_start_ns) / 1e6;
            const double vk_pres_ms = static_cast<double>(pres_done_ns - pres_start_ns) / 1e6;
            if (dt_ms > w64_dt) {
                w64_n = prof_presents;
                w64_dt = dt_ms;
                w64_gap = gap_ms;
                w64_acq = acq_ms;
                w64_wait = wait_ms;
                w64_qlk = qlk_ms;
                w64_pres = vk_pres_ms;
            }
            auto log_spike = [&] {
                std::fprintf(
                    stderr,
                    "[arms-vr] present spike (#%llu): dt=%.2fms (gap=%.2fms acq=%.2fms wait=%.2fms qlk=%.2fms vk_pres=%.2fms)\n",
                    static_cast<unsigned long long>(prof_presents), dt_ms, gap_ms, acq_ms, wait_ms, qlk_ms, vk_pres_ms);
            };
            if (prof_presents > 700) {
                if (dt_ms > 20.0 && major_spikes_700 < 6) {
                    ++major_spikes_700;
                    log_spike();
                } else if (dt_ms > 18.0 && dt_ms <= 20.0 && minor_spikes_700 < 6) {
                    ++minor_spikes_700;
                    log_spike();
                }
            } else if (prof_presents > 600 && dt_ms > 18.0 && spike_logs_600 < 4) {
                ++spike_logs_600;
                log_spike();
            }
        }
        last_prof_present_ns = presented_ns;
        if (prof_presents % 300 == 0 && fps_tracker_.sample_count() > 0) {
            std::fprintf(
                stderr,
                "[arms-vr] present pacing (#%llu): avg=%.2fms (%.1f FPS) min=%.2fms max=%.2fms (mode=%s, pace=%s) | "
                "w64=#%llu(%.2fms: gap=%.2f acq=%.2f wait=%.2f qlk=%.2f pres=%.2f)\n",
                static_cast<unsigned long long>(prof_presents), fps_tracker_.avg_frame_ms(), fps_tracker_.avg_fps(),
                fps_tracker_.min_frame_ms(), fps_tracker_.max_frame_ms(), present_mode_name(active_present_mode_),
                target_period_ns > 0 ? target_fps_to_string(cur_tfps) : "native", static_cast<unsigned long long>(w64_n),
                w64_dt, w64_gap,
                w64_acq, w64_wait, w64_qlk, w64_pres);
        }
    }

    if (show_fps) {
        if (presented_ns - last_hud_update_ns_ >= 125'000'000LL && fps_tracker_.sample_count() > 0) {
            last_hud_update_ns_ = presented_ns;
            const double fps = fps_tracker_.avg_fps();
            const double ms = fps_tracker_.avg_frame_ms();
            char buf[64];
            std::snprintf(buf, sizeof buf, "%5.1f FPS | %5.2f ms", fps, ms);
            if (hud_text_ != buf) {
                hud_text_ = buf;
                hud_fps_ = fps;
                ++hud_gen_;
            }
            wchar_t wtitle[128];
            std::swprintf(wtitle, 128, L"ARMS (arms-vr) \u2014 %.1f FPS | %.2f ms  [F1: Impostazioni]", fps, ms);
            post_window_title(wtitle);
            last_title_had_fps_ = true;
        }
    } else if (last_title_had_fps_) {
        last_title_had_fps_ = false;
        post_window_title(L"ARMS (arms-vr)");
    }

    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) {
        {
            std::lock_guard<std::mutex> qlk(queue_mutex());
            vkDeviceWaitIdle(ctx_->device);
        }
        destroy_swapchain();
        return create_swapchain(error);
    }
    return r == VK_SUCCESS;
}

void set_present_target_factory(PresentTargetFactory factory) {
    std::lock_guard<std::mutex> lk(g_present_factory_mu);
    g_present_factory = std::move(factory);
}

PresentTargetFactory get_present_target_factory() {
    std::lock_guard<std::mutex> lk(g_present_factory_mu);
    return g_present_factory;
}

}  // namespace armsvr::vk

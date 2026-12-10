#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "app/launcher.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <windows.h>
#include <windowsx.h>
#include <dwmapi.h>

#include "runtime/desktop_input.h"
#include "runtime/nn_audio.h"

namespace armsvr {
namespace {

constexpr int kClientW = 920;
constexpr int kClientH = 684;
constexpr UINT_PTR kToastTimerId = 1001;

// ARMS-inspired high-contrast neon palette
struct Color {
    std::uint8_t r, g, b, a;
    constexpr COLORREF cref() const { return RGB(r, g, b); }
};

constexpr Color kColBgDark     = {0x14, 0x16, 0x1F, 0xFF};  // #14161F anthracite / midnight blue
constexpr Color kColBgStripe   = {0x19, 0x1D, 0x2A, 0xFF};  // subtle diagonal stripe
constexpr Color kColHeaderBg   = {0x0F, 0x11, 0x19, 0xFF};  // deep banner dark
constexpr Color kColCard       = {0x1D, 0x21, 0x30, 0xFF};  // #1D2130 elevated card
constexpr Color kColCardHover  = {0x24, 0x2A, 0x3E, 0xFF};  // hovered row tint
constexpr Color kColInset      = {0x12, 0x15, 0x20, 0xFF};  // inset dropdown / track
constexpr Color kColBorder     = {0x31, 0x3A, 0x56, 0xFF};  // crisp card border
constexpr Color kColInk        = {0x09, 0x0B, 0x12, 0xFF};  // comic/arcade ink outline
constexpr Color kColShadow     = {0x06, 0x08, 0x0E, 0xB8};  // hard offset card shadow
constexpr Color kColYellow     = {0xFF, 0xE6, 0x00, 0xFF};  // #FFE600 ARMS neon yellow
constexpr Color kColYellowHi   = {0xFF, 0xF2, 0x4D, 0xFF};  // hover neon yellow
constexpr Color kColYellowPr   = {0xDF, 0xC8, 0x00, 0xFF};  // pressed yellow
constexpr Color kColCyan       = {0x00, 0xD4, 0xFF, 0xFF};  // #00D4FF electric cyan
constexpr Color kColCyanDark   = {0x13, 0x2C, 0x3D, 0xFF};  // dark cyan surface
constexpr Color kColMagenta    = {0xFF, 0x1E, 0x6E, 0xFF};  // #FF1E6E neon fuchsia/magenta
constexpr Color kColMagentaDk  = {0x38, 0x14, 0x28, 0xFF};  // dark magenta surface
constexpr Color kColTextPri    = {0xF4, 0xF7, 0xFF, 0xFF};  // crisp near-white text
constexpr Color kColTextSec    = {0x9D, 0xA8, 0xC7, 0xFF};  // readable secondary text
constexpr Color kColTextMuted  = {0x75, 0x81, 0xA3, 0xFF};  // subtle hint text
constexpr Color kColGreenOk    = {0x29, 0xE3, 0x8C, 0xFF};  // active OpenXR badge green

constexpr float kWorldScaleFixed = 12.5f;  // Fixed internal VR world scale (not exposed in launcher UI)

constexpr float kEyeHeightMin = 0.60f;
constexpr float kEyeHeightMax = 2.20f;
constexpr float kEyeHeightStep = 0.01f;
constexpr float kEyeHeightDef = 1.43f;

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int need = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (need <= 1) return {};
    std::wstring out(static_cast<std::size_t>(need - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), need);
    return out;
}

// ---------------------------------------------------------------------------
// Analytical anti-aliased 32-bit BGRA DIB canvas + ClearType GDI text
// ---------------------------------------------------------------------------
struct Canvas {
    HDC dc = nullptr;
    HBITMAP bmp = nullptr;
    HGDIOBJ old_bmp = nullptr;
    std::uint32_t* px = nullptr;
    int w = 0;
    int h = 0;
    bool gdi_dirty = false;

    ~Canvas() { destroy(); }

    void destroy() {
        if (dc && old_bmp) SelectObject(dc, old_bmp);
        if (bmp) DeleteObject(bmp);
        if (dc) DeleteDC(dc);
        dc = nullptr;
        bmp = nullptr;
        old_bmp = nullptr;
        px = nullptr;
        w = h = 0;
        gdi_dirty = false;
    }

    bool ensure(HDC ref_dc, int nw, int nh) {
        nw = std::max(1, nw);
        nh = std::max(1, nh);
        if (dc && bmp && px && w == nw && h == nh) return true;
        destroy();
        dc = CreateCompatibleDC(ref_dc);
        if (!dc) return false;
        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = nw;
        bmi.bmiHeader.biHeight = -nh;  // top-down BGRA
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        void* bits = nullptr;
        bmp = CreateDIBSection(ref_dc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
        if (!bmp || !bits) {
            destroy();
            return false;
        }
        old_bmp = SelectObject(dc, bmp);
        px = static_cast<std::uint32_t*>(bits);
        w = nw;
        h = nh;
        gdi_dirty = false;
        return true;
    }

    void begin_cpu() {
        if (gdi_dirty) {
            GdiFlush();
            gdi_dirty = false;
        }
    }

    static std::uint32_t pack_bgra(Color c) {
        return (std::uint32_t(c.b)) | (std::uint32_t(c.g) << 8) | (std::uint32_t(c.r) << 16) | (0xFFu << 24);
    }

    inline void blend_pixel(int x, int y, Color c, std::uint32_t eff_alpha) {
        if (eff_alpha == 0 || x < 0 || y < 0 || x >= w || y >= h) return;
        std::uint32_t& dst = px[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)];
        if (eff_alpha >= 255u) {
            dst = pack_bgra(c);
            return;
        }
        const std::uint32_t inv = 255u - eff_alpha;
        const std::uint32_t db = dst & 0xFFu;
        const std::uint32_t dg = (dst >> 8) & 0xFFu;
        const std::uint32_t dr = (dst >> 16) & 0xFFu;
        const std::uint32_t ob = (c.b * eff_alpha + db * inv + 127u) / 255u;
        const std::uint32_t og = (c.g * eff_alpha + dg * inv + 127u) / 255u;
        const std::uint32_t or_ = (c.r * eff_alpha + dr * inv + 127u) / 255u;
        dst = ob | (og << 8) | (or_ << 16) | (0xFFu << 24);
    }

    void fill_solid_rect(int x0, int y0, int x1, int y1, Color c) {
        begin_cpu();
        x0 = std::clamp(x0, 0, w);
        x1 = std::clamp(x1, 0, w);
        y0 = std::clamp(y0, 0, h);
        y1 = std::clamp(y1, 0, h);
        if (x0 >= x1 || y0 >= y1) return;
        if (c.a == 255) {
            const std::uint32_t packed = pack_bgra(c);
            for (int y = y0; y < y1; ++y) {
                std::uint32_t* row = px + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
                std::fill(row + x0, row + x1, packed);
            }
        } else {
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) blend_pixel(x, y, c, c.a);
        }
    }

    // Subtle ARMS diagonal kinetic stripes over dark anthracite base.
    void fill_arms_striped_bg(int x0, int y0, int x1, int y1, Color base, Color stripe, int period, int stripe_w) {
        begin_cpu();
        x0 = std::clamp(x0, 0, w);
        x1 = std::clamp(x1, 0, w);
        y0 = std::clamp(y0, 0, h);
        y1 = std::clamp(y1, 0, h);
        if (x0 >= x1 || y0 >= y1) return;
        period = std::max(8, period);
        stripe_w = std::clamp(stripe_w, 2, period - 2);
        const std::uint32_t p_base = pack_bgra(base);
        for (int y = y0; y < y1; ++y) {
            std::uint32_t* row = px + static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
            for (int x = x0; x < x1; ++x) {
                // Lean right at ~56 deg: d = x + y * 0.72
                const float diag = static_cast<float>(x) + static_cast<float>(y) * 0.72f;
                float mod = std::fmod(diag, static_cast<float>(period));
                if (mod < 0.0f) mod += static_cast<float>(period);
                // Smooth 1px anti-aliased edge on both sides of each stripe
                const float cov_in = std::clamp(mod + 0.5f, 0.0f, 1.0f);
                const float cov_out = std::clamp(static_cast<float>(stripe_w) - mod + 0.5f, 0.0f, 1.0f);
                const float cov = std::min(cov_in, cov_out);
                if (cov <= 0.0f) {
                    row[x] = p_base;
                } else {
                    row[x] = p_base;
                    blend_pixel(x, y, stripe, static_cast<std::uint32_t>(cov * 255.0f + 0.5f));
                }
            }
        }
    }

    // Exact analytic SDF slanted parallelogram: top edge [x+skew .. x+w], bottom edge [x .. x+w-skew].
    // Supports negative skew as well; uniform perpendicular border width on all 4 edges.
    void draw_slanted_box(float x, float y, float bw, float bh, float skew, Color fill, float border_w, Color border) {
        begin_cpu();
        if (bw <= 0.5f || bh <= 0.5f) return;
        const float min_x = x + std::min(0.0f, skew) - 2.0f;
        const float max_x = x + bw + std::max(0.0f, -skew) + 2.0f;
        const int ix0 = std::max(0, static_cast<int>(std::floor(min_x)));
        const int ix1 = std::min(w, static_cast<int>(std::ceil(max_x)));
        const int iy0 = std::max(0, static_cast<int>(std::floor(y - 2.0f)));
        const int iy1 = std::min(h, static_cast<int>(std::ceil(y + bh + 2.0f)));
        const float cos_t = bh / std::sqrt(bh * bh + skew * skew);
        const float inv_h = 1.0f / bh;

        for (int py = iy0; py < iy1; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            const float t = (fy - y) * inv_h;
            const float lx = x + skew * (1.0f - t);
            const float rx = x + bw - skew * t;
            const float dy_top = fy - y;
            const float dy_bot = (y + bh) - fy;
            const float d_vert = std::min(dy_top, dy_bot);

            for (int px_i = ix0; px_i < ix1; ++px_i) {
                const float fx = static_cast<float>(px_i) + 0.5f;
                const float d_left = (fx - lx) * cos_t;
                const float d_right = (rx - fx) * cos_t;
                const float sd = std::min(d_vert, std::min(d_left, d_right));
                const float cov_outer = std::clamp(sd + 0.5f, 0.0f, 1.0f);
                if (cov_outer <= 0.0f) continue;

                if (border_w > 0.01f && border.a > 0) {
                    const float cov_inner = std::clamp(sd - border_w + 0.5f, 0.0f, 1.0f);
                    const float cov_bd = std::max(0.0f, cov_outer - cov_inner);
                    if (cov_inner > 0.0f && fill.a > 0) {
                        blend_pixel(px_i, py, fill, static_cast<std::uint32_t>(cov_inner * fill.a + 0.5f));
                    }
                    if (cov_bd > 0.0f) {
                        blend_pixel(px_i, py, border, static_cast<std::uint32_t>(cov_bd * border.a + 0.5f));
                    }
                } else if (fill.a > 0) {
                    blend_pixel(px_i, py, fill, static_cast<std::uint32_t>(cov_outer * fill.a + 0.5f));
                }
            }
        }
    }

    // Analytic SDF anti-aliased rounded rectangle.
    void draw_rrect(float x, float y, float bw, float bh, float radius, Color fill, float border_w, Color border) {
        begin_cpu();
        if (bw <= 0.5f || bh <= 0.5f) return;
        const float r = std::clamp(radius, 0.0f, std::min(bw, bh) * 0.5f);
        const float cx = x + bw * 0.5f;
        const float cy = y + bh * 0.5f;
        const float hx = bw * 0.5f - r;
        const float hy = bh * 0.5f - r;
        const int ix0 = std::max(0, static_cast<int>(std::floor(x - 2.0f)));
        const int ix1 = std::min(w, static_cast<int>(std::ceil(x + bw + 2.0f)));
        const int iy0 = std::max(0, static_cast<int>(std::floor(y - 2.0f)));
        const int iy1 = std::min(h, static_cast<int>(std::ceil(y + bh + 2.0f)));

        for (int py = iy0; py < iy1; ++py) {
            const float qy = std::fabs((static_cast<float>(py) + 0.5f) - cy) - hy;
            const float qy_pos = std::max(qy, 0.0f);
            for (int px_i = ix0; px_i < ix1; ++px_i) {
                const float qx = std::fabs((static_cast<float>(px_i) + 0.5f) - cx) - hx;
                const float qx_pos = std::max(qx, 0.0f);
                const float outside = std::sqrt(qx_pos * qx_pos + qy_pos * qy_pos);
                const float inside = std::min(std::max(qx, qy), 0.0f);
                const float sd = r - (outside + inside);  // positive inside
                const float cov_outer = std::clamp(sd + 0.5f, 0.0f, 1.0f);
                if (cov_outer <= 0.0f) continue;

                if (border_w > 0.01f && border.a > 0) {
                    const float cov_inner = std::clamp(sd - border_w + 0.5f, 0.0f, 1.0f);
                    const float cov_bd = std::max(0.0f, cov_outer - cov_inner);
                    if (cov_inner > 0.0f && fill.a > 0)
                        blend_pixel(px_i, py, fill, static_cast<std::uint32_t>(cov_inner * fill.a + 0.5f));
                    if (cov_bd > 0.0f)
                        blend_pixel(px_i, py, border, static_cast<std::uint32_t>(cov_bd * border.a + 0.5f));
                } else if (fill.a > 0) {
                    blend_pixel(px_i, py, fill, static_cast<std::uint32_t>(cov_outer * fill.a + 0.5f));
                }
            }
        }
    }

    // Analytic SDF anti-aliased circle.
    void draw_circle(float cx, float cy, float radius, Color fill, float border_w, Color border) {
        begin_cpu();
        const int ix0 = std::max(0, static_cast<int>(std::floor(cx - radius - 2.0f)));
        const int ix1 = std::min(w, static_cast<int>(std::ceil(cx + radius + 2.0f)));
        const int iy0 = std::max(0, static_cast<int>(std::floor(cy - radius - 2.0f)));
        const int iy1 = std::min(h, static_cast<int>(std::ceil(cy + radius + 2.0f)));
        for (int py = iy0; py < iy1; ++py) {
            const float dy = (static_cast<float>(py) + 0.5f) - cy;
            for (int px_i = ix0; px_i < ix1; ++px_i) {
                const float dx = (static_cast<float>(px_i) + 0.5f) - cx;
                const float sd = radius - std::sqrt(dx * dx + dy * dy);
                const float cov_outer = std::clamp(sd + 0.5f, 0.0f, 1.0f);
                if (cov_outer <= 0.0f) continue;
                if (border_w > 0.01f && border.a > 0) {
                    const float cov_inner = std::clamp(sd - border_w + 0.5f, 0.0f, 1.0f);
                    const float cov_bd = std::max(0.0f, cov_outer - cov_inner);
                    if (cov_inner > 0.0f && fill.a > 0)
                        blend_pixel(px_i, py, fill, static_cast<std::uint32_t>(cov_inner * fill.a + 0.5f));
                    if (cov_bd > 0.0f)
                        blend_pixel(px_i, py, border, static_cast<std::uint32_t>(cov_bd * border.a + 0.5f));
                } else if (fill.a > 0) {
                    blend_pixel(px_i, py, fill, static_cast<std::uint32_t>(cov_outer * fill.a + 0.5f));
                }
            }
        }
    }

    // Crisp anti-aliased chevron arrow (downward) for custom dropdown selectors.
    void draw_chevron_down(float cx, float cy, float half_w, float half_h, float thickness, Color c) {
        begin_cpu();
        const int ix0 = std::max(0, static_cast<int>(std::floor(cx - half_w - thickness - 2.0f)));
        const int ix1 = std::min(w, static_cast<int>(std::ceil(cx + half_w + thickness + 2.0f)));
        const int iy0 = std::max(0, static_cast<int>(std::floor(cy - half_h - thickness - 2.0f)));
        const int iy1 = std::min(h, static_cast<int>(std::ceil(cy + half_h + thickness + 2.0f)));
        auto dist_seg = [](float px_f, float py_f, float ax, float ay, float bx, float by) {
            const float vx = bx - ax, vy = by - ay;
            const float wx = px_f - ax, wy = py_f - ay;
            const float denom = vx * vx + vy * vy;
            const float t = denom > 1e-6f ? std::clamp((wx * vx + wy * vy) / denom, 0.0f, 1.0f) : 0.0f;
            const float dx = px_f - (ax + t * vx);
            const float dy = py_f - (ay + t * vy);
            return std::sqrt(dx * dx + dy * dy);
        };
        const float x_l = cx - half_w, x_r = cx + half_w;
        const float y_t = cy - half_h, y_b = cy + half_h;
        for (int py = iy0; py < iy1; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            for (int px_i = ix0; px_i < ix1; ++px_i) {
                const float fx = static_cast<float>(px_i) + 0.5f;
                const float d = std::min(dist_seg(fx, fy, x_l, y_t, cx, y_b), dist_seg(fx, fy, cx, y_b, x_r, y_t));
                const float cov = std::clamp(thickness * 0.5f - d + 0.5f, 0.0f, 1.0f);
                if (cov > 0.0f) blend_pixel(px_i, py, c, static_cast<std::uint32_t>(cov * c.a + 0.5f));
            }
        }
    }

    void draw_text(HFONT font, Color col, RECT r, const wchar_t* text, UINT fmt) {
        if (!dc || !text) return;
        HGDIOBJ old_f = SelectObject(dc, font);
        SetTextColor(dc, col.cref());
        SetBkMode(dc, TRANSPARENT);
        DrawTextW(dc, text, -1, &r, fmt | DT_NOPREFIX);
        SelectObject(dc, old_f);
        gdi_dirty = true;
    }
};

// ---------------------------------------------------------------------------
// Interactive Widget IDs
// ---------------------------------------------------------------------------
enum WidgetId : int {
    kWidNone = 0,
    // Slanted top tabs
    kWidTabVideo = 100,
    kWidTabVr = 101,
    kWidTabAudioControls = 102,
    // Tab 0: Generale / Video
    kWidDropWinMode = 200,
    kWidDropResScale = 201,
    kWidDropAniso = 202,
    kWidDropPost = 203,
    kWidDropPresent = 204,
    kWidDropTargetFps = 205,
    kWidTogShowFps = 206,
    // Tab 1: Impostazioni VR (NO resolution selector, NO world scale slider)
    kWidTogVrFxaa = 300,
    kWidTogVrSharpen = 301,
    kWidTogVrMirror = 302,
    kWidTogVrShadows = 303,
    kWidTogVrDynRes = 304,
    kWidSldVrFpHeight = 311,
    // Tab 2: Audio & Comandi
    kWidDropAudio = 400,
    kWidBtnRefreshAudio = 401,
    kWidDropControllerStyle = 402,
    // Fixed Bottom Bar
    kWidBtnReset = 500,
    kWidBtnSave = 501,
    kWidBtnLaunchDesktop = 502,
    kWidBtnLaunchVr = 503,
};

struct DipRect {
    int x = 0, y = 0, w = 0, h = 0;
    int skew = 0;  // >0 for slanted parallelogram hit testing

    bool contains_px(int px, int py, int dpi) const {
        const auto S = [dpi](int d) { return MulDiv(d, dpi, 96); };
        const int rx = S(x), ry = S(y), rw = S(w), rh = S(h);
        if (py < ry || py >= ry + rh) return false;
        if (skew == 0) return px >= rx && px < rx + rw;
        const float sk = static_cast<float>(S(skew));
        const float t = static_cast<float>(py - ry) / std::max(1.0f, static_cast<float>(rh));
        const float lx = static_cast<float>(rx) + sk * (1.0f - t);
        const float rr = static_cast<float>(rx + rw) - sk * t;
        return static_cast<float>(px) >= lx && static_cast<float>(px) < rr;
    }

    RECT to_rect(int dpi) const {
        const auto S = [dpi](int d) { return MulDiv(d, dpi, 96); };
        return RECT{S(x), S(y), S(x + w), S(y + h)};
    }
};

struct HitRegion {
    WidgetId id = kWidNone;
    DipRect rect{};
};

// ---------------------------------------------------------------------------
// Custom Dark ARMS Dropdown Popup Window
// ---------------------------------------------------------------------------
struct LauncherState;

struct PopupDropdown {
    HWND hwnd = nullptr;
    LauncherState* owner = nullptr;
    WidgetId owner_widget = kWidNone;
    std::vector<std::wstring> items;
    int selected = 0;
    int hovered = -1;
    int scroll_top = 0;
    int max_visible = 8;
    int item_h_dip = 34;
    Canvas canvas;

    void close();
};

// ---------------------------------------------------------------------------
// Main Launcher State
// ---------------------------------------------------------------------------
struct LauncherState {
    LauncherOptions opts;
    LauncherResult result{};
    int dpi = 96;
    int active_tab = 0;  // 0 = Generale/Video, 1 = Impostazioni VR, 2 = Audio & Comandi
    HWND hwnd = nullptr;
    Canvas canvas;
    PopupDropdown popup;

    std::vector<audio::AudioOutputDevice> audio_devices;
    std::wstring default_audio_name;

    std::vector<HitRegion> hits;
    WidgetId hover_id = kWidNone;
    WidgetId pressed_id = kWidNone;
    WidgetId drag_slider = kWidNone;
    bool tracking_mouse = false;

    std::wstring toast_text;
    Color toast_color = kColCyan;

    // GDI ClearType Fonts
    HFONT f_logo = nullptr;       // Heavy italic ARMS logo
    HFONT f_title = nullptr;      // Heavy italic header title
    HFONT f_tab = nullptr;        // Heavy italic slanted tabs
    HFONT f_cta = nullptr;        // Heavy italic GIOCA CTA
    HFONT f_cta_sub = nullptr;    // Bold uppercase CTA sublabel
    HFONT f_tag = nullptr;        // Bold italic section tags
    HFONT f_btn = nullptr;        // Bold italic action buttons
    HFONT f_label = nullptr;      // Clean semibold option labels
    HFONT f_body = nullptr;       // Clean readable dropdown / body
    HFONT f_small = nullptr;      // Clean sublabels & notes
    HFONT f_micro = nullptr;      // Compact diagram labels
    HFONT f_value = nullptr;      // Bold tabular slider readouts

    int S(int dip) const { return MulDiv(dip, dpi, 96); }
    float Sf(float dip) const { return dip * (static_cast<float>(dpi) / 96.0f); }

    void create_fonts() {
        destroy_fonts();
        auto mk = [&](int pt, int weight, BOOL italic, const wchar_t* face = L"Segoe UI") -> HFONT {
            return CreateFontW(-MulDiv(pt, dpi, 72), 0, 0, 0, weight, italic, FALSE, FALSE, DEFAULT_CHARSET,
                               OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS,
                               face);
        };
        f_logo    = mk(24, FW_BLACK, TRUE, L"Segoe UI Black");
        f_title   = mk(15, FW_BLACK, TRUE, L"Segoe UI");
        f_tab     = mk(11, FW_EXTRABOLD, TRUE, L"Segoe UI");
        f_cta     = mk(15, FW_BLACK, TRUE, L"Segoe UI");
        f_cta_sub = mk(7, FW_BOLD, FALSE, L"Segoe UI");
        f_tag     = mk(9, FW_EXTRABOLD, TRUE, L"Segoe UI");
        f_btn     = mk(9, FW_EXTRABOLD, TRUE, L"Segoe UI");
        f_label   = mk(10, FW_SEMIBOLD, FALSE, L"Segoe UI");
        f_body    = mk(9, FW_NORMAL, FALSE, L"Segoe UI");
        f_small   = mk(8, FW_NORMAL, FALSE, L"Segoe UI");
        f_micro   = mk(7, FW_SEMIBOLD, FALSE, L"Segoe UI");
        f_value   = mk(10, FW_BOLD, FALSE, L"Consolas");
    }

    void destroy_fonts() {
        HFONT* all[] = {&f_logo, &f_title, &f_tab, &f_cta, &f_cta_sub, &f_tag,
                        &f_btn,  &f_label, &f_body, &f_small, &f_micro, &f_value};
        for (HFONT* f : all) {
            if (*f) {
                DeleteObject(*f);
                *f = nullptr;
            }
        }
    }

    void refresh_audio_devices() {
        audio_devices = audio::enumerate_output_devices();
        default_audio_name = L"Nessun dispositivo attivo";
        for (const auto& d : audio_devices) {
            if (d.is_default) {
                default_audio_name = utf8_to_wide(d.name);
                break;
            }
        }
    }

    void show_toast(const std::wstring& msg, Color col) {
        toast_text = msg;
        toast_color = col;
        if (hwnd) {
            SetTimer(hwnd, kToastTimerId, 2400, nullptr);
            InvalidateRect(hwnd, nullptr, FALSE);
        }
    }

    void switch_tab(int tab) {
        popup.close();
        active_tab = std::clamp(tab, 0, 2);
        hover_id = kWidNone;
        pressed_id = kWidNone;
        drag_slider = kWidNone;
        if (hwnd) InvalidateRect(hwnd, nullptr, FALSE);
    }

    // ---- Dropdown options / selection helpers ----
    std::vector<std::wstring> dropdown_items(WidgetId id) const {
        switch (id) {
            case kWidDropWinMode:
                return {L"Finestra", L"Senza bordi (Borderless Fullscreen)", L"Schermo intero"};
            case kWidDropResScale:
                return {L"1x (1080p nativa)", L"1.5x (1440p \u2014 2880x1620)", L"2x (4K \u2014 3840x2160)"};
            case kWidDropAniso:
                return {L"Off (Predefinito del gioco)", L"4x (Sampler 3D)", L"8x (Sampler 3D)",
                        L"16x (Massimo, Sampler 3D)"};
            case kWidDropPost:
                return {L"Off (Blit diretto)", L"FXAA (Anti-aliasing rapido)", L"FSR 1.0 (EASU + RCAS)"};
            case kWidDropPresent:
                return {L"Auto (MAILBOX se disponibile, altrimenti FIFO)", L"MAILBOX (Triplo buffering, bassa latenza)",
                        L"FIFO (VSync hardware)"};
            case kWidDropTargetFps: {
                std::vector<std::wstring> v;
                for (const wchar_t* l : kTargetFpsLabels) v.emplace_back(l);
                return v;
            }
            case kWidDropControllerStyle: {
                std::vector<std::wstring> v;
                for (const wchar_t* l : kControllerStyleLabels) v.emplace_back(l);
                return v;
            }
            case kWidDropAudio: {
                std::vector<std::wstring> v;
                v.emplace_back(L"Predefinito di Windows (eMultimedia, automatico)");
                for (const auto& d : audio_devices) {
                    std::wstring label = utf8_to_wide(d.name);
                    if (d.is_default) label += L" [Predefinito]";
                    v.push_back(std::move(label));
                }
                return v;
            }
            default:
                return {};
        }
    }

    int dropdown_selected(WidgetId id) const {
        const HostSettings& hs = result.settings;
        switch (id) {
            case kWidDropWinMode:
                return hs.window_mode == WindowMode::Borderless ? 1 : (hs.window_mode == WindowMode::Fullscreen ? 2 : 0);
            case kWidDropResScale:
                return hs.resolution_scale == ResolutionScale::X1_5 ? 1 : (hs.resolution_scale == ResolutionScale::X2 ? 2 : 0);
            case kWidDropAniso:
                return hs.anisotropy == AnisotropyLevel::X4    ? 1
                     : hs.anisotropy == AnisotropyLevel::X8  ? 2
                     : hs.anisotropy == AnisotropyLevel::X16 ? 3
                                                             : 0;
            case kWidDropPost:
                return hs.post_process == PostProcessMode::Fxaa ? 1 : (hs.post_process == PostProcessMode::Fsr1 ? 2 : 0);
            case kWidDropPresent:
                return hs.present_mode == PresentModePref::Mailbox ? 1
                     : hs.present_mode == PresentModePref::Fifo    ? 2
                                                                   : 0;
            case kWidDropTargetFps:
                return target_fps_index(hs.target_fps);
            case kWidDropControllerStyle:
                return controller_style_index(hs.controller_style);
            case kWidDropAudio: {
                if (hs.audio_device_id.empty()) return 0;
                for (std::size_t i = 0; i < audio_devices.size(); ++i)
                    if (audio_devices[i].id == hs.audio_device_id) return static_cast<int>(i + 1);
                return 0;
            }
            default:
                return 0;
        }
    }

    void apply_dropdown_selection(WidgetId id, int idx) {
        HostSettings& hs = result.settings;
        switch (id) {
            case kWidDropWinMode:
                hs.window_mode = (idx == 1) ? WindowMode::Borderless : (idx == 2) ? WindowMode::Fullscreen : WindowMode::Windowed;
                break;
            case kWidDropResScale:
                hs.resolution_scale = (idx == 1) ? ResolutionScale::X1_5 : (idx == 2) ? ResolutionScale::X2 : ResolutionScale::X1;
                break;
            case kWidDropAniso:
                hs.anisotropy = (idx == 1) ? AnisotropyLevel::X4
                              : (idx == 2) ? AnisotropyLevel::X8
                              : (idx == 3) ? AnisotropyLevel::X16
                                           : AnisotropyLevel::Off;
                break;
            case kWidDropPost:
                hs.post_process = (idx == 1) ? PostProcessMode::Fxaa : (idx == 2) ? PostProcessMode::Fsr1 : PostProcessMode::Off;
                break;
            case kWidDropPresent:
                hs.present_mode = (idx == 1) ? PresentModePref::Mailbox
                                : (idx == 2) ? PresentModePref::Fifo
                                             : PresentModePref::Auto;
                break;
            case kWidDropTargetFps:
                hs.target_fps = target_fps_from_index(idx);
                break;
            case kWidDropControllerStyle:
                hs.controller_style = controller_style_from_index(idx);
                break;
            case kWidDropAudio:
                if (idx > 0 && static_cast<std::size_t>(idx - 1) < audio_devices.size())
                    hs.audio_device_id = audio_devices[static_cast<std::size_t>(idx - 1)].id;
                else
                    hs.audio_device_id.clear();
                break;
            default:
                break;
        }
        if (hwnd) InvalidateRect(hwnd, nullptr, FALSE);
    }

    // ---- Slider coordinate & update helpers ----
    static constexpr int kSliderTrackX = 298;
    static constexpr int kSliderTrackW = 450;

    void update_slider_from_mouse_x(WidgetId id, int px_x) {
        if (id != kWidSldVrFpHeight) return;
        const float tx0 = Sf(static_cast<float>(kSliderTrackX));
        const float tw = Sf(static_cast<float>(kSliderTrackW));
        const float t = std::clamp((static_cast<float>(px_x) - tx0) / std::max(1.0f, tw), 0.0f, 1.0f);
        const float raw = kEyeHeightMin + t * (kEyeHeightMax - kEyeHeightMin);
        const float snapped = std::round(raw / kEyeHeightStep) * kEyeHeightStep;
        result.settings.vr_fp_height = std::clamp(snapped, kEyeHeightMin, kEyeHeightMax);
        if (hwnd) InvalidateRect(hwnd, nullptr, FALSE);
    }

    void step_slider(WidgetId id, int steps) {
        if (id != kWidSldVrFpHeight) return;
        const float v = result.settings.vr_fp_height + static_cast<float>(steps) * kEyeHeightStep;
        result.settings.vr_fp_height =
            std::clamp(std::round(v / kEyeHeightStep) * kEyeHeightStep, kEyeHeightMin, kEyeHeightMax);
        if (hwnd) InvalidateRect(hwnd, nullptr, FALSE);
    }

    // ---- Drawing Primitives in DIP coordinates ----
    void reg_hit(WidgetId id, DipRect r) { hits.push_back({id, r}); }

    void draw_card(int x, int y, int w, int h, Color border = kColBorder) {
        canvas.draw_rrect(Sf(static_cast<float>(x + 3)), Sf(static_cast<float>(y + 4)), Sf(static_cast<float>(w)),
                          Sf(static_cast<float>(h)), Sf(6.0f), kColShadow, 0.0f, kColShadow);
        canvas.draw_rrect(Sf(static_cast<float>(x)), Sf(static_cast<float>(y)), Sf(static_cast<float>(w)),
                          Sf(static_cast<float>(h)), Sf(6.0f), kColCard, Sf(2.0f), border);
    }

    void draw_section_tag(int x, int y, int w, int h, const wchar_t* text, Color fill, Color txt_col) {
        const float sk = Sf(10.0f);
        canvas.draw_slanted_box(Sf(static_cast<float>(x + 2)), Sf(static_cast<float>(y + 2)), Sf(static_cast<float>(w)),
                                Sf(static_cast<float>(h)), sk, kColInk, 0.0f, kColInk);
        canvas.draw_slanted_box(Sf(static_cast<float>(x)), Sf(static_cast<float>(y)), Sf(static_cast<float>(w)),
                                Sf(static_cast<float>(h)), sk, fill, Sf(1.5f), kColInk);
        RECT tr{S(x + 12), S(y), S(x + w - 10), S(y + h)};
        canvas.draw_text(f_tag, txt_col, tr, text, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    }

    void draw_slanted_button(WidgetId id, DipRect r, const wchar_t* label, const wchar_t* sub, Color fill,
                             Color fill_hov, Color fill_pr, Color bd, Color bd_hov, Color txt_col, Color sub_col,
                             HFONT label_font, Color shadow_col = kColShadow) {
        reg_hit(id, r);
        const bool hov = (hover_id == id);
        const bool pr = (pressed_id == id);
        const float off = pr ? 1.5f : 0.0f;
        const Color cur_fill = pr ? fill_pr : hov ? fill_hov : fill;
        const Color cur_bd = hov ? bd_hov : bd;
        const float sk = Sf(static_cast<float>(r.skew));

        // Offset ARMS shadow
        canvas.draw_slanted_box(Sf(static_cast<float>(r.x + 3)), Sf(static_cast<float>(r.y + 4)),
                                Sf(static_cast<float>(r.w)), Sf(static_cast<float>(r.h)), sk, shadow_col, 0.0f,
                                shadow_col);
        canvas.draw_slanted_box(Sf(static_cast<float>(r.x)) + Sf(off), Sf(static_cast<float>(r.y)) + Sf(off),
                                Sf(static_cast<float>(r.w)), Sf(static_cast<float>(r.h)), sk, cur_fill,
                                Sf(hov ? 2.5f : 2.0f), cur_bd);

        const int pad = r.skew + 6;
        if (sub && sub[0]) {
            RECT r1{S(r.x + pad) + S(static_cast<int>(off)), S(r.y + 4) + S(static_cast<int>(off)),
                    S(r.x + r.w - pad) + S(static_cast<int>(off)), S(r.y + (r.h * 60) / 100) + S(static_cast<int>(off))};
            RECT r2{S(r.x + pad) + S(static_cast<int>(off)), S(r.y + (r.h * 56) / 100) + S(static_cast<int>(off)),
                    S(r.x + r.w - pad) + S(static_cast<int>(off)), S(r.y + r.h - 4) + S(static_cast<int>(off))};
            canvas.draw_text(label_font, txt_col, r1, label, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            canvas.draw_text(f_cta_sub, sub_col, r2, sub, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        } else {
            RECT tr{S(r.x + pad) + S(static_cast<int>(off)), S(r.y) + S(static_cast<int>(off)),
                    S(r.x + r.w - pad) + S(static_cast<int>(off)), S(r.y + r.h) + S(static_cast<int>(off))};
            canvas.draw_text(label_font, txt_col, tr, label, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }
    }

    void draw_dropdown_widget(WidgetId id, DipRect r) {
        reg_hit(id, r);
        const bool hov = (hover_id == id) || (popup.hwnd && popup.owner_widget == id);
        const bool open = (popup.hwnd && popup.owner_widget == id);
        const Color bd = open ? kColYellow : hov ? kColCyan : kColBorder;
        const Color bg = hov ? Color{0x18, 0x1E, 0x2F, 0xFF} : kColInset;

        canvas.draw_rrect(Sf(static_cast<float>(r.x)), Sf(static_cast<float>(r.y)), Sf(static_cast<float>(r.w)),
                          Sf(static_cast<float>(r.h)), Sf(5.0f), bg, Sf(hov ? 2.0f : 1.5f), bd);

        // Right slanted chevron cap
        const int cap_w = 34;
        const Color cap_bg = open ? kColYellow : hov ? kColCyanDark : Color{0x1D, 0x24, 0x36, 0xFF};
        canvas.draw_slanted_box(Sf(static_cast<float>(r.x + r.w - cap_w - 4)), Sf(static_cast<float>(r.y + 3)),
                                Sf(static_cast<float>(cap_w + 1)), Sf(static_cast<float>(r.h - 6)), Sf(6.0f), cap_bg,
                                0.0f, cap_bg);
        canvas.draw_chevron_down(Sf(static_cast<float>(r.x + r.w - cap_w / 2 - 2)),
                                 Sf(static_cast<float>(r.y + r.h / 2)), Sf(5.0f), Sf(3.0f), Sf(2.0f),
                                 open ? kColInk : hov ? kColCyan : kColTextSec);

        const auto items = dropdown_items(id);
        const int sel = dropdown_selected(id);
        const std::wstring cur =
            (sel >= 0 && static_cast<std::size_t>(sel) < items.size()) ? items[static_cast<std::size_t>(sel)] : L"-";
        RECT tr{S(r.x + 12), S(r.y), S(r.x + r.w - cap_w - 10), S(r.y + r.h)};
        canvas.draw_text(f_body, kColTextPri, tr, cur.c_str(),
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    }

    void draw_toggle_row(WidgetId id, int x, int y, int w, int h, const wchar_t* title, const wchar_t* desc,
                         bool on, const wchar_t* on_lbl, const wchar_t* off_lbl, Color active_accent = kColCyan) {
        const DipRect row_r{x, y, w, h, 0};
        reg_hit(id, row_r);
        const bool hov = (hover_id == id);

        if (hov) {
            canvas.draw_rrect(Sf(static_cast<float>(x)), Sf(static_cast<float>(y)), Sf(static_cast<float>(w)),
                              Sf(static_cast<float>(h)), Sf(5.0f), kColCardHover, Sf(1.5f),
                              Color{active_accent.r, active_accent.g, active_accent.b, 0x90});
        } else {
            canvas.draw_rrect(Sf(static_cast<float>(x)), Sf(static_cast<float>(y)), Sf(static_cast<float>(w)),
                              Sf(static_cast<float>(h)), Sf(5.0f), Color{0x18, 0x1C, 0x2A, 0xCC}, Sf(1.0f),
                              Color{0x27, 0x2F, 0x46, 0xFF});
        }

        // Left vertical accent indicator
        const Color bar_c = on ? active_accent : Color{0x3E, 0x48, 0x66, 0xFF};
        canvas.draw_slanted_box(Sf(static_cast<float>(x + 6)), Sf(static_cast<float>(y + 6)), Sf(7.0f),
                                Sf(static_cast<float>(h - 12)), Sf(3.0f), bar_c, 0.0f, bar_c);

        // Title & description (single-line clean alignment)
        const int tx = x + 22;
        const int text_right = x + w - 216;
        if (h >= 40) {
            canvas.draw_text(f_label, kColTextPri, {S(tx), S(y + 3), S(text_right), S(y + 23)}, title,
                             DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            canvas.draw_text(f_small, kColTextSec, {S(tx), S(y + 22), S(text_right), S(y + h - 3)}, desc,
                             DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        } else {
            // Compact 36 DIP row: title left, subtle description right of title
            const int title_w = 232;
            canvas.draw_text(f_label, kColTextPri, {S(tx), S(y), S(tx + title_w), S(y + h)}, title,
                             DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            canvas.draw_text(f_small, kColTextSec, {S(tx + title_w + 6), S(y), S(text_right), S(y + h)}, desc,
                             DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        }

        // Right slanted status pill + neon switch
        const int pill_w = 128;
        const int pill_h = 24;
        const int sw_w = 52;
        const int sw_h = 22;
        const int sw_x = x + w - sw_w - 12;
        const int sw_y = y + (h - sw_h) / 2;
        const int pill_x = sw_x - pill_w - 10;
        const int pill_y = y + (h - pill_h) / 2;

        const Color pill_bg = on ? Color{active_accent.r, active_accent.g, active_accent.b, 0x2E} : kColInset;
        const Color pill_bd = on ? active_accent : Color{0x44, 0x4F, 0x6E, 0xFF};
        canvas.draw_slanted_box(Sf(static_cast<float>(pill_x)), Sf(static_cast<float>(pill_y)),
                                Sf(static_cast<float>(pill_w)), Sf(static_cast<float>(pill_h)), Sf(7.0f), pill_bg,
                                Sf(1.5f), pill_bd);
        canvas.draw_text(f_tag, on ? active_accent : kColTextMuted,
                         {S(pill_x + 6), S(pill_y), S(pill_x + pill_w - 6), S(pill_y + pill_h)},
                         on ? on_lbl : off_lbl, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

        // Toggle switch capsule
        const Color track_bg = on ? active_accent : Color{0x27, 0x2F, 0x44, 0xFF};
        const Color track_bd = hov ? kColYellow : on ? active_accent : Color{0x52, 0x5E, 0x80, 0xFF};
        canvas.draw_rrect(Sf(static_cast<float>(sw_x)), Sf(static_cast<float>(sw_y)), Sf(static_cast<float>(sw_w)),
                          Sf(static_cast<float>(sw_h)), Sf(11.0f), track_bg, Sf(1.5f), track_bd);

        const float knob_r = Sf(8.0f);
        const float knob_cx = on ? Sf(static_cast<float>(sw_x + sw_w - 12)) : Sf(static_cast<float>(sw_x + 12));
        const float knob_cy = Sf(static_cast<float>(sw_y + sw_h / 2));
        canvas.draw_circle(knob_cx, knob_cy, knob_r, on ? kColInk : Color{0xC6, 0xD0, 0xE6, 0xFF}, Sf(1.5f),
                           on ? kColYellow : kColInk);
    }

    void draw_slider_row(WidgetId id, int y, const wchar_t* label, const wchar_t* sub, float val, float vmin,
                         float vmax, float vdef, const wchar_t* val_str, const wchar_t* min_str,
                         const wchar_t* max_str, Color accent) {
        const int row_x = 38, row_w = 844, row_h = 48;
        const DipRect hit_r{kSliderTrackX - 16, y, kSliderTrackW + 148, row_h, 0};
        reg_hit(id, hit_r);
        const bool active = (drag_slider == id);
        const bool hov = (hover_id == id) || active;

        canvas.draw_rrect(Sf(static_cast<float>(row_x)), Sf(static_cast<float>(y)), Sf(static_cast<float>(row_w)),
                          Sf(static_cast<float>(row_h)), Sf(5.0f),
                          hov ? kColCardHover : Color{0x18, 0x1C, 0x2A, 0xCC}, Sf(hov ? 1.5f : 1.0f),
                          active ? kColYellow : hov ? accent : Color{0x27, 0x2F, 0x46, 0xFF});

        // Label + sub on left
        canvas.draw_text(f_label, kColTextPri, {S(row_x + 14), S(y + 4), S(kSliderTrackX - 16), S(y + 24)}, label,
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        canvas.draw_text(f_small, kColTextSec, {S(row_x + 14), S(y + 24), S(kSliderTrackX - 16), S(y + row_h - 4)}, sub,
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        // Slider track
        const float tx = Sf(static_cast<float>(kSliderTrackX));
        const float tw = Sf(static_cast<float>(kSliderTrackW));
        const float ty = Sf(static_cast<float>(y + 18));
        const float th = Sf(8.0f);
        const float frac = std::clamp((val - vmin) / std::max(1e-5f, vmax - vmin), 0.0f, 1.0f);
        const float def_frac = std::clamp((vdef - vmin) / std::max(1e-5f, vmax - vmin), 0.0f, 1.0f);

        canvas.draw_rrect(tx, ty, tw, th, Sf(4.0f), kColInset, Sf(1.0f), kColBorder);
        if (frac > 0.002f) {
            canvas.draw_rrect(tx, ty, std::max(Sf(8.0f), tw * frac), th, Sf(4.0f), active ? kColYellow : accent, 0.0f,
                              accent);
        }

        // Default marker notch on track
        const float def_x = tx + tw * def_frac;
        canvas.fill_solid_rect(static_cast<int>(def_x - Sf(1.0f)), static_cast<int>(ty - Sf(4.0f)),
                               static_cast<int>(def_x + Sf(1.5f)), static_cast<int>(ty + th + Sf(4.0f)), kColYellow);

        // Slanted ARMS slider thumb
        const float thumb_w = Sf(16.0f);
        const float thumb_h = Sf(22.0f);
        const float thumb_cx = tx + tw * frac;
        const float thumb_cy = ty + th * 0.5f;
        canvas.draw_slanted_box(thumb_cx - thumb_w * 0.5f, thumb_cy - thumb_h * 0.5f, thumb_w, thumb_h, Sf(4.0f),
                                active ? kColYellow : hov ? kColYellowHi : kColTextPri, Sf(2.0f),
                                active ? kColMagenta : kColInk);

        // Min / Max captions under track
        canvas.draw_text(f_micro, kColTextMuted, {S(kSliderTrackX), S(y + 30), S(kSliderTrackX + 90), S(y + 45)},
                         min_str, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        canvas.draw_text(f_micro, kColTextMuted,
                         {S(kSliderTrackX + kSliderTrackW - 90), S(y + 30), S(kSliderTrackX + kSliderTrackW), S(y + 45)},
                         max_str, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);

        // Slanted bold value badge on right
        const int vx = kSliderTrackX + kSliderTrackW + 18;
        const int vw = 104, vh = 30, vy = y + (row_h - vh) / 2;
        canvas.draw_slanted_box(Sf(static_cast<float>(vx)), Sf(static_cast<float>(vy)), Sf(static_cast<float>(vw)),
                                Sf(static_cast<float>(vh)), Sf(8.0f), kColInset, Sf(1.8f),
                                active ? kColYellow : accent);
        canvas.draw_text(f_value, kColYellow, {S(vx + 8), S(vy), S(vx + vw - 8), S(vy + vh)}, val_str,
                         DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }

    // ---- Tab Renderers ----
    void paint_header() {
        canvas.fill_arms_striped_bg(0, 0, canvas.w, S(86), kColHeaderBg, Color{0x15, 0x19, 0x26, 0xFF}, S(22), S(8));

        // Kinetic ARMS left & right decorative slashes
        canvas.draw_slanted_box(Sf(-10.0f), Sf(0.0f), Sf(26.0f), Sf(82.0f), Sf(18.0f), kColMagenta, 0.0f, kColMagenta);
        canvas.draw_slanted_box(Sf(canvas.w * 96.0f / dpi - 22.0f), Sf(0.0f), Sf(34.0f), Sf(82.0f), Sf(18.0f),
                                Color{0x00, 0xD4, 0xFF, 0x30}, 0.0f, kColCyan);

        // ARMS Neon-Yellow slanted emblem
        canvas.draw_slanted_box(Sf(29.0f), Sf(18.0f), Sf(144.0f), Sf(52.0f), Sf(15.0f), kColCyan, 0.0f, kColCyan);
        canvas.draw_slanted_box(Sf(24.0f), Sf(14.0f), Sf(144.0f), Sf(52.0f), Sf(15.0f), kColYellow, Sf(2.5f), kColInk);
        canvas.draw_text(f_logo, kColInk, {S(34), S(14), S(162), S(66)}, L"ARMS",
                         DT_CENTER | DT_VCENTER | DT_SINGLELINE);

        // Title & Subtitle
        canvas.draw_text(f_title, kColYellow, {S(182), S(14), S(580), S(44)}, L"PC VR LAUNCHER",
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        canvas.draw_text(f_small, kColTextSec, {S(184), S(45), S(590), S(66)},
                         L"STATIC RECOMPILATION  \u00b7  VULKAN 1.3  \u00b7  OPENXR 6DOF",
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        // OpenXR status slanted badge (right)
        const bool xr_ready = opts.openxr_compiled;
        const Color pill_bg = xr_ready ? Color{0x10, 0x33, 0x2B, 0xFF} : kColMagentaDk;
        const Color pill_bd = xr_ready ? kColGreenOk : kColMagenta;
        const Color pill_tx = xr_ready ? kColGreenOk : Color{0xFF, 0x99, 0xBC, 0xFF};
        canvas.draw_slanted_box(Sf(606.0f), Sf(14.0f), Sf(290.0f), Sf(32.0f), Sf(10.0f), pill_bg, Sf(2.0f), pill_bd);
        std::wstring xr_lbl = L"OPENXR: BUILD DESKTOP";
        if (xr_ready) {
            xr_lbl = opts.openxr_runtime_name.empty()
                         ? L"OPENXR: PRONTO (VR ATTIVO)"
                         : (L"OPENXR: " + utf8_to_wide(opts.openxr_runtime_name));
        }
        canvas.draw_text(f_small, pill_tx, {S(620), S(14), S(884), S(46)}, xr_lbl.c_str(),
                         DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        const std::wstring data_lbl =
            L"DATI: " + utf8_to_wide(opts.extracted_dir.empty() ? "extracted" : opts.extracted_dir);
        canvas.draw_text(f_small, kColTextMuted, {S(606), S(50), S(896), S(68)}, data_lbl.c_str(),
                         DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        // Multi-accent ARMS kinetic divider rule (yellow / cyan / magenta)
        canvas.fill_solid_rect(0, S(82), S(610), S(86), kColYellow);
        canvas.fill_solid_rect(S(610), S(82), S(780), S(86), kColCyan);
        canvas.fill_solid_rect(S(780), S(82), canvas.w, S(86), kColMagenta);
    }

    void paint_tabs() {
        struct TabDef {
            WidgetId id;
            const wchar_t* label;
            int x;
        };
        const TabDef tabs[3] = {
            {kWidTabVideo, L"GENERALE / VIDEO", 24},
            {kWidTabVr, L"IMPOSTAZIONI VR", 317},
            {kWidTabAudioControls, L"AUDIO & COMANDI", 610},
        };
        for (int i = 0; i < 3; ++i) {
            const DipRect r{tabs[i].x, 96, 286, 42, 14};
            reg_hit(tabs[i].id, r);
            const bool active = (active_tab == i);
            const bool hov = (hover_id == tabs[i].id);
            const Color accent = (i == 1) ? kColMagenta : kColCyan;

            if (active) {
                canvas.draw_slanted_box(Sf(static_cast<float>(r.x + 3)), Sf(static_cast<float>(r.y + 4)),
                                        Sf(static_cast<float>(r.w)), Sf(static_cast<float>(r.h)), Sf(14.0f), accent,
                                        0.0f, accent);
                canvas.draw_slanted_box(Sf(static_cast<float>(r.x)), Sf(static_cast<float>(r.y)),
                                        Sf(static_cast<float>(r.w)), Sf(static_cast<float>(r.h)), Sf(14.0f), kColYellow,
                                        Sf(2.5f), kColInk);
                canvas.draw_text(f_tab, kColInk, {S(r.x + 18), S(r.y), S(r.x + r.w - 18), S(r.y + r.h)},
                                 tabs[i].label, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            } else {
                canvas.draw_slanted_box(Sf(static_cast<float>(r.x + 2)), Sf(static_cast<float>(r.y + 3)),
                                        Sf(static_cast<float>(r.w)), Sf(static_cast<float>(r.h)), Sf(14.0f), kColShadow,
                                        0.0f, kColShadow);
                canvas.draw_slanted_box(Sf(static_cast<float>(r.x)), Sf(static_cast<float>(r.y)),
                                        Sf(static_cast<float>(r.w)), Sf(static_cast<float>(r.h)), Sf(14.0f),
                                        hov ? kColCardHover : kColCard, Sf(hov ? 2.2f : 1.8f),
                                        hov ? accent : kColBorder);
                canvas.draw_text(f_tab, hov ? kColTextPri : kColTextSec,
                                 {S(r.x + 18), S(r.y), S(r.x + r.w - 18), S(r.y + r.h)}, tabs[i].label,
                                 DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            }
        }
    }

    void paint_tab_video() {
        draw_card(24, 148, 872, 444);
        draw_section_tag(38, 160, 326, 26, L"VIDEO, RISOLUZIONE & DISPLAY", kColYellow, kColInk);
        canvas.draw_text(f_small, kColCyan, {S(630), S(162), S(878), S(186)},
                         L"ALT+INVIO: SCHERMO INTERO IN GIOCO", DT_RIGHT | DT_VCENTER | DT_SINGLELINE);

        struct DropRow {
            WidgetId id;
            const wchar_t* label;
            const wchar_t* hint;
        };
        const DropRow rows[] = {
            {kWidDropWinMode, L"Modalit\u00e0 finestra", L"Alt+Invio in gioco"},
            {kWidDropResScale, L"Scala risoluzione interna", L"Solo Desktop 16:9"},
            {kWidDropAniso, L"Filtro Anisotropico", L"Nitidezza superfici 3D"},
            {kWidDropPost, L"Post-processing / Upscaling", L"Solo uscita Desktop"},
            {kWidDropPresent, L"Present Mode (Swapchain)", L"Latenza / VSync"},
            {kWidDropTargetFps, L"Target FPS (Presentazione)", L"Simulazione fissa 60 Hz (1x)"},
        };

        int y = 200;
        for (const auto& row : rows) {
            canvas.draw_text(f_label, kColTextPri, {S(42), S(y), S(292), S(y + 34)}, row.label,
                             DT_LEFT | DT_VCENTER | DT_SINGLELINE);
            draw_dropdown_widget(row.id, {302, y, 408, 34, 0});
            canvas.draw_text(f_small, kColTextMuted, {S(722), S(y), S(880), S(y + 34)}, row.hint,
                             DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            y += 46;
        }

        // Crisp separator
        canvas.fill_solid_rect(S(40), S(482), S(880), S(484), kColBorder);

        // FPS Counter Toggle
        draw_toggle_row(kWidTogShowFps, 40, 494, 840, 46, L"Mostra contatore FPS",
                        L"Overlay prestazioni in alto a sinistra e barra del titolo", result.settings.show_fps,
                        L"ATTIVO", L"DISATTIVO", kColCyan);

        canvas.draw_text(f_small, kColTextMuted, {S(44), S(554), S(876), S(578)},
                         L"\u2022 Tutte le opzioni sono salvate in arms_vr.ini e sincronizzate con il menu rapido F1 in gioco.",
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    }

    void paint_tab_vr() {
        // Auto-resolution info strip (explicitly NO resolution selector in VR tab)
        canvas.draw_rrect(Sf(24.0f), Sf(148.0f), Sf(872.0f), Sf(36.0f), Sf(5.0f), kColCyanDark, Sf(1.5f), kColCyan);
        canvas.draw_slanted_box(Sf(32.0f), Sf(154.0f), Sf(126.0f), Sf(24.0f), Sf(8.0f), kColCyan, 0.0f, kColCyan);
        canvas.draw_text(f_tag, kColInk, {S(38), S(154), S(152), S(178)}, L"AUTO 90 FPS",
                         DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        canvas.draw_text(f_small, kColTextPri, {S(168), S(148), S(884), S(184)},
                         L"La risoluzione VR \u00e8 gestita automaticamente per mantenere 90 FPS stereo sul visore OpenXR.",
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        // Upper card: 5 clean VR toggles with comfortable breathing room
        draw_card(24, 196, 872, 266);
        draw_section_tag(38, 208, 320, 24, L"QUALIT\u00c0 & PRESTAZIONI OPENXR", kColCyan, kColInk);

        const HostSettings& hs = result.settings;
        draw_toggle_row(kWidTogVrFxaa, 38, 244, 844, 38, L"Anti-Aliasing VR (FXAA)",
                        L"Anti-aliasing nel blit stereo OpenXR", hs.vr_fxaa, L"FXAA ON", L"OFF", kColCyan);
        draw_toggle_row(kWidTogVrSharpen, 38, 286, 844, 38, L"Sharpening VR",
                        L"Nitidezza adattiva leggera sui dettagli", hs.vr_sharpening, L"ON", L"OFF", kColCyan);
        draw_toggle_row(kWidTogVrMirror, 38, 328, 844, 38, L"Mirror Desktop in VR",
                        L"Anteprima sul monitor (Off = massimi FPS)", hs.vr_desktop_mirror, L"ON 30 HZ", L"OFF",
                        kColCyan);
        draw_toggle_row(kWidTogVrShadows, 38, 370, 844, 38, L"Ottimizzazione Ombre Eye 1",
                        L"Riusa le shadow map di Eye 0 su Eye 1", hs.vr_skip_eye1_shadows, L"SALTA EYE 1", L"COMPLETE",
                        kColCyan);
        draw_toggle_row(kWidTogVrDynRes, 38, 412, 844, 38, L"Risoluzione dinamica interna",
                        L"Scaler interno nativo ARMS in combattimento", hs.vr_dynamic_res, L"DINAMICA", L"BLOCCATA",
                        kColMagenta);

        // Lower compact card: 6DOF camera eye height only (vr_world_scale stays fixed internally at 12.5)
        draw_card(24, 474, 872, 114, Color{0x44, 0x2A, 0x46, 0xFF});
        draw_section_tag(38, 486, 266, 24, L"CALIBRAZIONE CAMERA 6DOF", kColMagenta, kColTextPri);
        canvas.draw_text(f_small, kColTextMuted, {S(520), S(488), S(880), S(510)},
                         L"Trascina, usa la rotellina o doppio clic per default",
                         DT_RIGHT | DT_VCENTER | DT_SINGLELINE);

        wchar_t eh_buf[32]{};
        std::swprintf(eh_buf, std::size(eh_buf), L"%.2f m", hs.vr_fp_height);
        draw_slider_row(kWidSldVrFpHeight, 522, L"Altezza occhi", L"vr_fp_height  \u00b7  default 1.43 m",
                        hs.vr_fp_height, kEyeHeightMin, kEyeHeightMax, kEyeHeightDef, eh_buf, L"0.60 m", L"2.20 m",
                        kColMagenta);
    }

    void paint_controller_diagram_card(int x, int y, int w, int h) {
        draw_card(x, y, w, h);
        const ControllerStyle pref_style = result.settings.controller_style;
        const bool has_xinput = desktop_input_probe_xinput();
        const ControllerStyle eff_style = resolve_controller_style(pref_style, opts.openxr_compiled, has_xinput);
        const wchar_t* title = L"NINTENDO SWITCH / JOY-CON";
        if (eff_style == ControllerStyle::XboxQuest3) {
            title = (pref_style == ControllerStyle::Auto) ? L"AUTO: XBOX / META QUEST 3" : L"XBOX / META QUEST 3";
        } else if (eff_style == ControllerStyle::PlayStation) {
            title = L"PLAYSTATION (DUALSENSE)";
        } else if (pref_style == ControllerStyle::Auto) {
            title = L"AUTO: NINTENDO SWITCH";
        }
        draw_section_tag(x + 12, y + 10, w - 24, 24, title, kColCyan, kColInk);

        auto draw_pill = [&](int px, int py, int pw, int ph, const wchar_t* lbl, Color bg, Color fg, Color bd) {
            canvas.draw_rrect(Sf(static_cast<float>(px)), Sf(static_cast<float>(py)), Sf(static_cast<float>(pw)),
                              Sf(static_cast<float>(ph)), Sf(6.0f), bg, Sf(1.2f), bd);
            canvas.draw_text(f_micro, fg, {S(px), S(py), S(px + pw), S(py + ph)}, lbl,
                             DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        };

        const bool qx = (eff_style == ControllerStyle::XboxQuest3);
        const bool ps = (eff_style == ControllerStyle::PlayStation);
        const Color pill_bg{0x15, 0x1A, 0x28, 0xFF};
        const Color pill_bd{0x3E, 0x4A, 0x6B, 0xFF};

        // Triggers & bumpers
        draw_pill(x + 18, y + 42, 82, 22, ps ? L"ZL [L2]" : L"ZL [LT]", pill_bg, kColTextPri, pill_bd);
        draw_pill(x + 108, y + 42, 88, 22, ps ? L"L [L1]" : (qx ? L"L [Grip/LB]" : L"L [LB]"), pill_bg, kColTextPri,
                  pill_bd);
        draw_pill(x + w - 196, y + 42, 88, 22, ps ? L"R [R1]" : (qx ? L"R [Grip/RB]" : L"R [RB]"), pill_bg,
                  kColTextPri, pill_bd);
        draw_pill(x + w - 100, y + 42, 82, 22, ps ? L"ZR [R2]" : L"ZR [RT]", pill_bg, kColTextPri, pill_bd);

        // Dark controller body silhouette
        canvas.draw_rrect(Sf(static_cast<float>(x + 18)), Sf(static_cast<float>(y + 70)),
                          Sf(static_cast<float>(w - 36)), Sf(140.0f), Sf(18.0f), kColInset, Sf(1.6f), kColBorder);

        // - / + buttons
        draw_pill(x + w / 2 - 64, y + 80, 58, 20, ps ? L"- Share" : L"- View", kColCard, kColTextSec, pill_bd);
        draw_pill(x + w / 2 + 6, y + 80, 58, 20, ps ? L"+ Opt" : L"+ Menu", kColCard, kColTextSec, pill_bd);

        // Sticks + D-pad
        auto draw_stick = [&](int cx, int cy, int rad, const wchar_t* lbl, const wchar_t* sub) {
            canvas.draw_circle(Sf(static_cast<float>(cx)), Sf(static_cast<float>(cy)), Sf(static_cast<float>(rad)),
                               kColCard, Sf(2.0f), kColCyan);
            canvas.draw_text(f_small, kColTextPri, {S(cx - rad), S(cy - rad + 2), S(cx + rad), S(cy + 2)}, lbl,
                             DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            canvas.draw_text(f_micro, kColTextSec, {S(cx - rad), S(cy + 1), S(cx + rad), S(cy + rad - 2)}, sub,
                             DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        };
        draw_stick(x + 76, y + 124, 24, L"LS", qx ? L"Muovi" : L"L3");
        canvas.draw_rrect(Sf(static_cast<float>(x + 48)), Sf(static_cast<float>(y + 158)), Sf(56.0f), Sf(38.0f),
                          Sf(6.0f), kColCard, Sf(1.2f), pill_bd);
        canvas.draw_text(f_micro, kColTextPri, {S(x + 48), S(y + 161), S(x + 104), S(y + 178)}, L"D-Pad",
                         DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        canvas.draw_text(f_micro, kColTextSec, {S(x + 48), S(y + 177), S(x + 104), S(y + 194)}, L"Menu",
                         DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        draw_stick(x + w / 2 + 10, y + 174, 21, L"RS", L"R3");

        // Face button diamond
        const int dx = x + w - 88, dy = y + 142, dr = 17, sp = 26;
        auto draw_face = [&](int cx, int cy, const wchar_t* nbtn, const wchar_t* sub, Color bg, Color bd) {
            canvas.draw_circle(Sf(static_cast<float>(cx)), Sf(static_cast<float>(cy)), Sf(static_cast<float>(dr)), bg,
                               Sf(2.0f), bd);
            if (!sub || !sub[0]) {
                canvas.draw_text(f_label, kColTextPri, {S(cx - dr), S(cy - dr), S(cx + dr), S(cy + dr)}, nbtn,
                                 DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            } else {
                canvas.draw_text(f_small, kColTextPri, {S(cx - dr), S(cy - dr + 1), S(cx + dr), S(cy + 2)}, nbtn,
                                 DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                canvas.draw_text(f_micro, Color{0xEE, 0xF4, 0xFF, 0xFF},
                                 {S(cx - dr), S(cy + 1), S(cx + dr), S(cy + dr - 1)}, sub,
                                 DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            }
        };
        if (eff_style == ControllerStyle::XboxQuest3) {
            draw_face(dx, dy - sp, L"Y", nullptr, {0xD6, 0x8E, 0x16, 0xFF}, kColYellow);
            draw_face(dx - sp, dy, L"X", nullptr, {0x1F, 0x6C, 0xD8, 0xFF}, kColCyan);
            draw_face(dx + sp, dy, L"B", nullptr, {0xD4, 0x26, 0x4E, 0xFF}, kColMagenta);
            draw_face(dx, dy + sp, L"A", nullptr, {0x1B, 0x9C, 0x6E, 0xFF}, kColGreenOk);
        } else if (eff_style == ControllerStyle::PlayStation) {
            draw_face(dx, dy - sp, L"\u25b3", L"X", {0x1B, 0x9C, 0x6E, 0xFF}, kColGreenOk);
            draw_face(dx - sp, dy, L"\u25a1", L"Y", {0xC8, 0x3E, 0x9A, 0xFF}, kColMagenta);
            draw_face(dx + sp, dy, L"\u25cb", L"B", {0xD4, 0x26, 0x4E, 0xFF}, kColMagenta);
            draw_face(dx, dy + sp, L"\u00d7", L"A", {0x1F, 0x6C, 0xD8, 0xFF}, kColCyan);
        } else {
            draw_face(dx, dy - sp, L"X", L"xbY", {0x1F, 0x6C, 0xD8, 0xFF}, kColCyan);
            draw_face(dx - sp, dy, L"Y", L"xbX", {0x1B, 0x9C, 0x6E, 0xFF}, kColGreenOk);
            draw_face(dx + sp, dy, L"A", L"xbB", {0xD4, 0x26, 0x4E, 0xFF}, kColMagenta);
            draw_face(dx, dy + sp, L"B", L"xbA", {0xD6, 0x8E, 0x16, 0xFF}, kColYellow);
        }

        const wchar_t* legend =
            L"Nintendo fisico: Destra=A Conferma \u00b7 Sotto=B Indietro\n"
            L"Alto=X \u00b7 Sinistra=Y \u00b7 LT/RT=ZL/ZR \u00b7 LB/RB=L/R";
        if (eff_style == ControllerStyle::XboxQuest3) {
            legend =
                L"Xbox / Quest 3 Touch: A=Conferma \u00b7 B=Indietro \u00b7 X/Y=X/Y\n"
                L"VR Touch: Stick SX muovi \u00b7 Pugni/Presa Motion \u00b7 L3 Parata \u00b7 R3 Ricentra";
        } else if (eff_style == ControllerStyle::PlayStation) {
            legend =
                L"PlayStation: \u00d7=A Conferma \u00b7 \u25cb=B Indietro \u00b7 \u25b3=X \u00b7 \u25a1=Y\n"
                L"Grilletti L2/R2=ZL/ZR \u00b7 Dorsali L1/R1=L/R";
        }
        canvas.draw_text(f_small, kColTextSec, {S(x + 18), S(y + 218), S(x + w - 16), S(y + h - 8)}, legend,
                         DT_LEFT | DT_WORDBREAK);
    }

    void paint_keyboard_card(int x, int y, int w, int h) {
        draw_card(x, y, w, h);
        draw_section_tag(x + 12, y + 10, w - 24, 24, L"TASTIERA (MODALIT\u00c0 DESKTOP)", kColYellow, kColInk);

        struct KeyRow {
            const wchar_t* keys;
            const wchar_t* desc;
            bool hi;
        };
        const KeyRow rows[] = {
            {L"W A S D", L"Stick Sinistro (Movimento)", false},
            {L"Frecce", L"Croce direzionale (D-Pad)", false},
            {L"J  /  Invio", L"Pulsante A (Conferma)", true},
            {L"K  /  Back", L"Pulsante B (Indietro / Para)", true},
            {L"U  /  I", L"Pulsanti X / Y", false},
            {L"Q  /  E", L"Dorsali L / R (Pugno SX / DX)", false},
            {L"1  /  3", L"Grilletti ZL / ZR", false},
            {L"Spazio / Tab", L"Pausa (+)  \u00b7  Select (-)", false},
            {L"F1  \u00b7  Alt+Invio", L"Menu rapido  \u00b7  Schermo intero", true},
        };

        int ry = y + 42;
        for (const auto& kr : rows) {
            const Color kbg = kr.hi ? kColCyanDark : kColInset;
            const Color kbd = kr.hi ? kColCyan : kColBorder;
            const Color kfg = kr.hi ? kColCyan : kColYellow;
            canvas.draw_slanted_box(Sf(static_cast<float>(x + 16)), Sf(static_cast<float>(ry)), Sf(134.0f), Sf(21.0f),
                                    Sf(6.0f), kbg, Sf(1.2f), kbd);
            canvas.draw_text(f_micro, kfg, {S(x + 22), S(ry), S(x + 144), S(ry + 21)}, kr.keys,
                             DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            canvas.draw_text(f_small, kColTextPri, {S(x + 160), S(ry), S(x + w - 14), S(ry + 21)}, kr.desc,
                             DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            ry += 25;
        }
    }

    void paint_tab_audio_controls() {
        // Top Card: Audio WASAPI
        draw_card(24, 148, 872, 102);
        draw_section_tag(38, 158, 250, 24, L"AUDIO WASAPI (48 KHZ)", kColYellow, kColInk);
        const std::wstring def_info = L"Predefinito Windows: " + default_audio_name;
        canvas.draw_text(f_small, kColCyan, {S(304), S(160), S(880), S(182)}, def_info.c_str(),
                         DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        canvas.draw_text(f_label, kColTextPri, {S(40), S(196), S(214), S(230)}, L"Dispositivo di uscita",
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        draw_dropdown_widget(kWidDropAudio, {222, 196, 514, 34, 0});
        draw_slanted_button(kWidBtnRefreshAudio, {746, 196, 134, 34, 9}, L"AGGIORNA", nullptr, kColCyanDark,
                            Color{0x1B, 0x3D, 0x54, 0xFF}, Color{0x10, 0x26, 0x36, 0xFF}, kColCyan, kColYellow,
                            kColCyan, kColCyan, f_btn);

        // Middle strip: Controller / Icon Style selector
        draw_card(24, 260, 872, 50);
        canvas.draw_slanted_box(Sf(32.0f), Sf(268.0f), Sf(7.0f), Sf(34.0f), Sf(3.0f), kColMagenta, 0.0f, kColMagenta);
        canvas.draw_text(f_label, kColTextPri, {S(48), S(268), S(218), S(302)}, L"Stile icone / Controller",
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        draw_dropdown_widget(kWidDropControllerStyle, {222, 268, 316, 34, 0});
        canvas.draw_text(f_small, kColTextSec, {S(552), S(268), S(880), S(302)},
                         L"Sincronizzato con arms_vr.ini e menu rapido F1.",
                         DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

        // Bottom 2-column diagram cards
        paint_controller_diagram_card(24, 320, 428, 272);
        paint_keyboard_card(468, 320, 428, 272);
    }

    void paint_bottom_bar() {
        const int fy = 602;
        canvas.fill_solid_rect(0, S(fy), canvas.w, canvas.h, kColHeaderBg);
        canvas.fill_solid_rect(0, S(fy), S(660), S(fy + 2), kColBorder);
        canvas.fill_solid_rect(S(660), S(fy), canvas.w, S(fy + 2), kColYellow);

        // Ripristina Default
        draw_slanted_button(kWidBtnReset, {24, 620, 186, 44, 12}, L"RIPRISTINA DEFAULT", nullptr, kColCard,
                            kColMagentaDk, Color{0x28, 0x10, 0x1E, 0xFF}, Color{0x4E, 0x5A, 0x7E, 0xFF}, kColMagenta,
                            kColTextPri, kColTextSec, f_btn);

        // Salva (persists immediately to arms_vr.ini)
        draw_slanted_button(kWidBtnSave, {220, 620, 118, 44, 12}, L"SALVA", nullptr, kColCyanDark,
                            Color{0x1A, 0x42, 0x5C, 0xFF}, Color{0x0F, 0x26, 0x36, 0xFF}, kColCyan, kColYellow,
                            kColCyan, kColCyan, f_btn);

        // Feedback toast badge when Save / Reset clicked
        if (!toast_text.empty()) {
            const Color tbg{toast_color.r, toast_color.g, toast_color.b, 0x24};
            canvas.draw_slanted_box(Sf(348.0f), Sf(626.0f), Sf(172.0f), Sf(32.0f), Sf(9.0f), tbg, Sf(1.5f),
                                    toast_color);
            canvas.draw_text(f_micro, toast_color, {S(358), S(626), S(510), S(658)}, toast_text.c_str(),
                             DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        }

        // Secondary Desktop Launch
        draw_slanted_button(kWidBtnLaunchDesktop, {530, 620, 128, 44, 12}, L"DESKTOP", L"16:9 FLAT", kColCard,
                            kColCyanDark, kColInset, kColCyan, kColYellow, kColTextPri, kColCyan, f_btn);

        // Primary Hero CTA: ARMS Neon Yellow GIOCA (AVVIA VR)
        const wchar_t* cta_sub = opts.openxr_compiled ? L"AVVIA VR  \u00b7  OPENXR" : L"AVVIA VR  (--VR)";
        draw_slanted_button(kWidBtnLaunchVr, {668, 613, 228, 56, 15}, L"GIOCA", cta_sub, kColYellow, kColYellowHi,
                            kColYellowPr, kColInk, kColMagenta, kColInk, Color{0x28, 0x22, 0x00, 0xFF}, f_cta,
                            kColMagenta);
    }

    void paint_all(HDC target_dc, int cw, int ch) {
        if (!canvas.ensure(target_dc, cw, ch)) return;
        hits.clear();

        // Striped dark anthracite background
        canvas.fill_arms_striped_bg(0, S(86), cw, S(602), kColBgDark, kColBgStripe, S(28), S(10));

        paint_header();
        paint_tabs();
        if (active_tab == 0) paint_tab_video();
        else if (active_tab == 1) paint_tab_vr();
        else paint_tab_audio_controls();
        paint_bottom_bar();

        BitBlt(target_dc, 0, 0, cw, ch, canvas.dc, 0, 0, SRCCOPY);
    }

    WidgetId hit_test(int px, int py) const {
        for (auto it = hits.rbegin(); it != hits.rend(); ++it) {
            if (it->rect.contains_px(px, py, dpi)) return it->id;
        }
        return kWidNone;
    }

    DipRect widget_rect(WidgetId id) const {
        for (const auto& h : hits)
            if (h.id == id) return h.rect;
        return {};
    }

    void open_dropdown(WidgetId id);

    void on_widget_click(WidgetId id, int px_x) {
        switch (id) {
            case kWidTabVideo:
                switch_tab(0);
                break;
            case kWidTabVr:
                switch_tab(1);
                break;
            case kWidTabAudioControls:
                switch_tab(2);
                break;
            case kWidTogShowFps:
                result.settings.show_fps = !result.settings.show_fps;
                InvalidateRect(hwnd, nullptr, FALSE);
                break;
            case kWidTogVrFxaa:
                result.settings.vr_fxaa = !result.settings.vr_fxaa;
                InvalidateRect(hwnd, nullptr, FALSE);
                break;
            case kWidTogVrSharpen:
                result.settings.vr_sharpening = !result.settings.vr_sharpening;
                InvalidateRect(hwnd, nullptr, FALSE);
                break;
            case kWidTogVrMirror:
                result.settings.vr_desktop_mirror = !result.settings.vr_desktop_mirror;
                InvalidateRect(hwnd, nullptr, FALSE);
                break;
            case kWidTogVrShadows:
                result.settings.vr_skip_eye1_shadows = !result.settings.vr_skip_eye1_shadows;
                InvalidateRect(hwnd, nullptr, FALSE);
                break;
            case kWidTogVrDynRes:
                result.settings.vr_dynamic_res = !result.settings.vr_dynamic_res;
                InvalidateRect(hwnd, nullptr, FALSE);
                break;
            case kWidSldVrFpHeight:
                update_slider_from_mouse_x(id, px_x);
                break;
            case kWidDropWinMode:
            case kWidDropResScale:
            case kWidDropAniso:
            case kWidDropPost:
            case kWidDropPresent:
            case kWidDropTargetFps:
            case kWidDropAudio:
            case kWidDropControllerStyle:
                if (popup.hwnd && popup.owner_widget == id) {
                    popup.close();
                } else {
                    open_dropdown(id);
                }
                break;
            case kWidBtnRefreshAudio:
                refresh_audio_devices();
                show_toast(L"AUDIO AGGIORNATO", kColCyan);
                break;
            case kWidBtnReset:
                result.settings = HostSettings{};
                show_toast(L"DEFAULT RIPRISTINATI", kColYellow);
                break;
            case kWidBtnSave:
                update_host_settings(result.settings, true);
                audio::set_preferred_output_device(result.settings.audio_device_id);
                show_toast(L"\u2713 SALVATO IN INI", kColCyan);
                break;
            case kWidBtnLaunchDesktop:
                popup.close();
                result.action = LauncherAction::LaunchDesktop;
                DestroyWindow(hwnd);
                break;
            case kWidBtnLaunchVr:
                popup.close();
                result.action = LauncherAction::LaunchVr;
                DestroyWindow(hwnd);
                break;
            default:
                break;
        }
    }
};

// ---------------------------------------------------------------------------
// Popup Dropdown Implementation
// ---------------------------------------------------------------------------
void PopupDropdown::close() {
    if (hwnd) {
        HWND h = hwnd;
        hwnd = nullptr;
        owner_widget = kWidNone;
        DestroyWindow(h);
        if (owner && owner->hwnd) InvalidateRect(owner->hwnd, nullptr, FALSE);
    }
}

LRESULT CALLBACK popup_wnd_proc(HWND h, UINT msg, WPARAM w, LPARAM l) {
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(l);
        SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return DefWindowProcW(h, msg, w, l);
    }
    auto* pop = reinterpret_cast<PopupDropdown*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    if (!pop || !pop->owner) return DefWindowProcW(h, msg, w, l);
    LauncherState& st = *pop->owner;

    switch (msg) {
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = BeginPaint(h, &ps);
            RECT rc{};
            GetClientRect(h, &rc);
            const int cw = std::max<int>(1, rc.right - rc.left);
            const int ch = std::max<int>(1, rc.bottom - rc.top);
            if (pop->canvas.ensure(hdc, cw, ch)) {
                pop->canvas.fill_solid_rect(0, 0, cw, ch, Color{0x14, 0x18, 0x26, 0xFF});
                const int pad = st.S(4);
                const int ih = st.S(pop->item_h_dip);
                const int vis = std::min<int>(static_cast<int>(pop->items.size()), pop->max_visible);
                for (int i = 0; i < vis; ++i) {
                    const int idx = pop->scroll_top + i;
                    if (idx < 0 || static_cast<std::size_t>(idx) >= pop->items.size()) break;
                    const int y0 = pad + i * ih;
                    const bool is_sel = (idx == pop->selected);
                    const bool is_hov = (idx == pop->hovered);
                    if (is_hov) {
                        pop->canvas.fill_solid_rect(st.S(3), y0 + 1, cw - st.S(3), y0 + ih - 1,
                                                    Color{0x23, 0x2C, 0x45, 0xFF});
                        pop->canvas.fill_solid_rect(st.S(3), y0 + 2, st.S(7), y0 + ih - 2, kColYellow);
                    } else if (is_sel) {
                        pop->canvas.fill_solid_rect(st.S(3), y0 + 1, cw - st.S(3), y0 + ih - 1,
                                                    Color{0x1A, 0x26, 0x3A, 0xFF});
                        pop->canvas.fill_solid_rect(st.S(3), y0 + 2, st.S(6), y0 + ih - 2, kColCyan);
                    }
                    const Color tc = is_hov ? kColYellow : is_sel ? kColCyan : kColTextPri;
                    pop->canvas.draw_text(is_sel ? st.f_label : st.f_body, tc,
                                          {st.S(14), y0, cw - st.S(14), y0 + ih},
                                          pop->items[static_cast<std::size_t>(idx)].c_str(),
                                          DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
                }
                // Scrollbar indicator if needed
                if (static_cast<int>(pop->items.size()) > pop->max_visible) {
                    const int total = static_cast<int>(pop->items.size());
                    const int track_h = ch - pad * 2;
                    const int bar_h = std::max(st.S(20), (track_h * pop->max_visible) / total);
                    const int max_scroll = std::max(1, total - pop->max_visible);
                    const int bar_y = pad + ((track_h - bar_h) * pop->scroll_top) / max_scroll;
                    pop->canvas.fill_solid_rect(cw - st.S(6), bar_y, cw - st.S(3), bar_y + bar_h, kColCyan);
                }
                // Crisp outer electric cyan border
                const int bw = std::max(2, st.S(2));
                pop->canvas.fill_solid_rect(0, 0, cw, bw, kColCyan);
                pop->canvas.fill_solid_rect(0, ch - bw, cw, ch, kColCyan);
                pop->canvas.fill_solid_rect(0, 0, bw, ch, kColCyan);
                pop->canvas.fill_solid_rect(cw - bw, 0, cw, ch, kColCyan);
                BitBlt(hdc, 0, 0, cw, ch, pop->canvas.dc, 0, 0, SRCCOPY);
            }
            EndPaint(h, &ps);
            return 0;
        }
        case WM_MOUSEMOVE: {
            const int py = GET_Y_LPARAM(l);
            const int idx = pop->scroll_top + (py - st.S(4)) / std::max(1, st.S(pop->item_h_dip));
            const int clamped = (idx >= 0 && static_cast<std::size_t>(idx) < pop->items.size()) ? idx : -1;
            if (clamped != pop->hovered) {
                pop->hovered = clamped;
                InvalidateRect(h, nullptr, FALSE);
            }
            return 0;
        }
        case WM_MOUSEWHEEL: {
            const int delta = GET_WHEEL_DELTA_WPARAM(w);
            const int max_s = std::max(0, static_cast<int>(pop->items.size()) - pop->max_visible);
            pop->scroll_top = std::clamp(pop->scroll_top + (delta > 0 ? -1 : 1), 0, max_s);
            InvalidateRect(h, nullptr, FALSE);
            return 0;
        }
        case WM_LBUTTONUP: {
            const int py = GET_Y_LPARAM(l);
            const int idx = pop->scroll_top + (py - st.S(4)) / std::max(1, st.S(pop->item_h_dip));
            if (idx >= 0 && static_cast<std::size_t>(idx) < pop->items.size()) {
                const WidgetId wid = pop->owner_widget;
                pop->close();
                st.apply_dropdown_selection(wid, idx);
                return 0;
            }
            pop->close();
            return 0;
        }
        case WM_KEYDOWN: {
            const int n = static_cast<int>(pop->items.size());
            if (w == VK_ESCAPE) {
                pop->close();
                return 0;
            }
            if (w == VK_UP && n > 0) {
                pop->hovered = (pop->hovered <= 0) ? (n - 1) : (pop->hovered - 1);
                if (pop->hovered < pop->scroll_top) pop->scroll_top = pop->hovered;
                if (pop->hovered >= pop->scroll_top + pop->max_visible)
                    pop->scroll_top = std::max(0, pop->hovered - pop->max_visible + 1);
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            }
            if (w == VK_DOWN && n > 0) {
                pop->hovered = (pop->hovered < 0 || pop->hovered >= n - 1) ? 0 : (pop->hovered + 1);
                if (pop->hovered < pop->scroll_top) pop->scroll_top = pop->hovered;
                if (pop->hovered >= pop->scroll_top + pop->max_visible)
                    pop->scroll_top = std::max(0, pop->hovered - pop->max_visible + 1);
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            }
            if ((w == VK_RETURN || w == VK_SPACE) && pop->hovered >= 0 && pop->hovered < n) {
                const WidgetId wid = pop->owner_widget;
                const int sel = pop->hovered;
                pop->close();
                st.apply_dropdown_selection(wid, sel);
                return 0;
            }
            return 0;
        }
        case WM_ACTIVATE:
            if (LOWORD(w) == WA_INACTIVE) pop->close();
            return 0;
        case WM_DESTROY:
            pop->canvas.destroy();
            return 0;
        default:
            break;
    }
    return DefWindowProcW(h, msg, w, l);
}

void LauncherState::open_dropdown(WidgetId id) {
    popup.close();
    const DipRect dr = widget_rect(id);
    if (dr.w <= 0) return;

    popup.owner = this;
    popup.owner_widget = id;
    popup.items = dropdown_items(id);
    if (popup.items.empty()) return;
    popup.selected = dropdown_selected(id);
    popup.hovered = popup.selected;
    popup.scroll_top = std::max(0, std::min(popup.selected, static_cast<int>(popup.items.size()) - popup.max_visible));

    const int vis = std::min<int>(static_cast<int>(popup.items.size()), popup.max_visible);
    const int pop_w = S(dr.w);
    const int pop_h = vis * S(popup.item_h_dip) + S(8);

    POINT pt{S(dr.x), S(dr.y + dr.h + 2)};
    ClientToScreen(hwnd, &pt);

    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    if (HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST); mon && GetMonitorInfoW(mon, &mi)) {
        if (pt.y + pop_h > mi.rcWork.bottom) {
            POINT pt_top{S(dr.x), S(dr.y - 2)};
            ClientToScreen(hwnd, &pt_top);
            pt.y = std::max<LONG>(mi.rcWork.top, pt_top.y - pop_h);
        }
    }

    popup.hwnd = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, L"arms-vr-launcher-popup", L"",
                                 WS_POPUP | WS_VISIBLE, pt.x, pt.y, pop_w, pop_h, hwnd, nullptr,
                                 GetModuleHandleW(nullptr), &popup);
    if (popup.hwnd) {
        SetFocus(popup.hwnd);
        InvalidateRect(hwnd, nullptr, FALSE);
    }
}

// ---------------------------------------------------------------------------
// High-DPI Helper Functions (dynamic lookup for universal Windows support)
// ---------------------------------------------------------------------------
int query_window_dpi(HWND hwnd) {
    using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
    if (HMODULE u32 = GetModuleHandleW(L"user32.dll")) {
        if (auto* fn = reinterpret_cast<GetDpiForWindowFn>(
                reinterpret_cast<void*>(GetProcAddress(u32, "GetDpiForWindow")))) {
            if (hwnd) {
                const UINT d = fn(hwnd);
                if (d >= 72) return static_cast<int>(d);
            }
        }
    }
    HDC sdc = GetDC(nullptr);
    int d = 96;
    if (sdc) {
        d = std::max(96, GetDeviceCaps(sdc, LOGPIXELSX));
        ReleaseDC(nullptr, sdc);
    }
    return d;
}

void adjust_rect_for_dpi(RECT& r, DWORD style, DWORD ex_style, int dpi) {
    using AdjustWindowRectExForDpiFn = BOOL(WINAPI*)(LPRECT, DWORD, BOOL, DWORD, UINT);
    if (HMODULE u32 = GetModuleHandleW(L"user32.dll")) {
        if (auto* fn = reinterpret_cast<AdjustWindowRectExForDpiFn>(
                reinterpret_cast<void*>(GetProcAddress(u32, "AdjustWindowRectExForDpi")))) {
            if (fn(&r, style, FALSE, ex_style, static_cast<UINT>(dpi))) return;
        }
    }
    AdjustWindowRectEx(&r, style, FALSE, ex_style);
}

int clamp_dpi_to_work_area(int raw_dpi, const RECT& wa) {
    const int wa_w = std::max<int>(640, wa.right - wa.left);
    const int wa_h = std::max<int>(480, wa.bottom - wa.top);
    const int max_dpi_w = MulDiv(wa_w * 94 / 100, 96, kClientW + 24);
    const int max_dpi_h = MulDiv(wa_h * 94 / 100, 96, kClientH + 48);
    return std::clamp(raw_dpi, 96, std::max(96, std::min(max_dpi_w, max_dpi_h)));
}

// ---------------------------------------------------------------------------
// Main Launcher Window Procedure
// ---------------------------------------------------------------------------
LRESULT CALLBACK launcher_wnd_proc(HWND h, UINT msg, WPARAM w, LPARAM l) {
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(l);
        SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return DefWindowProcW(h, msg, w, l);
    }
    auto* st = reinterpret_cast<LauncherState*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    if (!st) return DefWindowProcW(h, msg, w, l);

    switch (msg) {
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = BeginPaint(h, &ps);
            RECT rc{};
            GetClientRect(h, &rc);
            st->paint_all(hdc, std::max<int>(1, rc.right - rc.left), std::max<int>(1, rc.bottom - rc.top));
            EndPaint(h, &ps);
            return 0;
        }
        case WM_SETCURSOR:
            if (LOWORD(l) == HTCLIENT) {
                SetCursor(LoadCursor(nullptr, (st->hover_id != kWidNone || st->drag_slider != kWidNone) ? IDC_HAND
                                                                                                        : IDC_ARROW));
                return TRUE;
            }
            break;
        case WM_MOUSEMOVE: {
            if (!st->tracking_mouse) {
                TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, h, 0};
                TrackMouseEvent(&tme);
                st->tracking_mouse = true;
            }
            const int px = GET_X_LPARAM(l);
            const int py = GET_Y_LPARAM(l);
            if (st->drag_slider != kWidNone) {
                st->update_slider_from_mouse_x(st->drag_slider, px);
                return 0;
            }
            const WidgetId hit = st->hit_test(px, py);
            if (hit != st->hover_id) {
                st->hover_id = hit;
                InvalidateRect(h, nullptr, FALSE);
            }
            return 0;
        }
        case WM_MOUSELEAVE:
            st->tracking_mouse = false;
            if (st->hover_id != kWidNone) {
                st->hover_id = kWidNone;
                InvalidateRect(h, nullptr, FALSE);
            }
            return 0;
        case WM_LBUTTONDOWN: {
            SetFocus(h);
            const int px = GET_X_LPARAM(l);
            const int py = GET_Y_LPARAM(l);
            const WidgetId hit = st->hit_test(px, py);
            if (st->popup.hwnd && hit != st->popup.owner_widget) st->popup.close();
            if (hit == kWidSldVrFpHeight) {
                st->drag_slider = hit;
                SetCapture(h);
                st->update_slider_from_mouse_x(hit, px);
                return 0;
            }
            st->pressed_id = hit;
            if (hit != kWidNone) SetCapture(h);
            InvalidateRect(h, nullptr, FALSE);
            return 0;
        }
        case WM_LBUTTONUP: {
            const int px = GET_X_LPARAM(l);
            const int py = GET_Y_LPARAM(l);
            if (st->drag_slider != kWidNone) {
                st->update_slider_from_mouse_x(st->drag_slider, px);
                st->drag_slider = kWidNone;
                ReleaseCapture();
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            }
            const WidgetId pr = st->pressed_id;
            st->pressed_id = kWidNone;
            if (GetCapture() == h) ReleaseCapture();
            const WidgetId hit = st->hit_test(px, py);
            if (pr != kWidNone && pr == hit) {
                st->on_widget_click(pr, px);
            } else {
                InvalidateRect(h, nullptr, FALSE);
            }
            return 0;
        }
        case WM_LBUTTONDBLCLK: {
            const int px = GET_X_LPARAM(l);
            const int py = GET_Y_LPARAM(l);
            const WidgetId hit = st->hit_test(px, py);
            if (hit == kWidSldVrFpHeight) {
                st->result.settings.vr_fp_height = kEyeHeightDef;
                st->show_toast(L"ALTEZZA = 1.43 m", kColYellow);
                return 0;
            }
            return 0;
        }
        case WM_MOUSEWHEEL: {
            if (st->hover_id == kWidSldVrFpHeight) {
                const int delta = GET_WHEEL_DELTA_WPARAM(w);
                st->step_slider(st->hover_id, delta > 0 ? 1 : -1);
                return 0;
            }
            return 0;
        }
        case WM_KEYDOWN: {
            const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
            const bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
            if (w == VK_TAB && ctrl) {
                st->switch_tab((st->active_tab + (shift ? 2 : 1)) % 3);
                return 0;
            }
            if (ctrl && (w == 'S' || w == 's')) {
                st->on_widget_click(kWidBtnSave, 0);
                return 0;
            }
            if (w == VK_RETURN) {
                st->on_widget_click(st->opts.openxr_compiled || st->opts.initial_vr ? kWidBtnLaunchVr
                                                                                    : kWidBtnLaunchDesktop,
                                    0);
                return 0;
            }
            if (w == VK_ESCAPE) {
                if (st->popup.hwnd) st->popup.close();
                else SendMessageW(h, WM_CLOSE, 0, 0);
                return 0;
            }
            return 0;
        }
        case WM_TIMER:
            if (w == kToastTimerId) {
                KillTimer(h, kToastTimerId);
                st->toast_text.clear();
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            }
            break;
        case WM_DPICHANGED: {
            st->popup.close();
            const int new_dpi = std::max(96, static_cast<int>(HIWORD(w)));
            MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
            RECT wa{0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)};
            if (HMONITOR mon = MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST); mon && GetMonitorInfoW(mon, &mi))
                wa = mi.rcWork;
            st->dpi = clamp_dpi_to_work_area(new_dpi, wa);
            st->create_fonts();
            const DWORD style = static_cast<DWORD>(GetWindowLongPtrW(h, GWL_STYLE));
            const DWORD ex_style = static_cast<DWORD>(GetWindowLongPtrW(h, GWL_EXSTYLE));
            RECT nr{0, 0, st->S(kClientW), st->S(kClientH)};
            adjust_rect_for_dpi(nr, style, ex_style, new_dpi);
            const auto* sug = reinterpret_cast<const RECT*>(l);
            SetWindowPos(h, nullptr, sug ? sug->left : 0, sug ? sug->top : 0, nr.right - nr.left, nr.bottom - nr.top,
                         SWP_NOZORDER | SWP_NOACTIVATE);
            InvalidateRect(h, nullptr, FALSE);
            return 0;
        }
        case WM_CLOSE:
            st->popup.close();
            st->result.action = LauncherAction::Cancel;
            DestroyWindow(h);
            return 0;
        case WM_DESTROY:
            KillTimer(h, kToastTimerId);
            st->popup.close();
            st->canvas.destroy();
            st->destroy_fonts();
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProcW(h, msg, w, l);
}

}  // namespace

LauncherResult run_launcher_dialog(const LauncherOptions& opts) {
    using SetProcessDpiAwarenessContextFn = BOOL(WINAPI*)(HANDLE);
    if (HMODULE u32 = GetModuleHandleW(L"user32.dll")) {
        if (auto* set_dpi = reinterpret_cast<SetProcessDpiAwarenessContextFn>(
                reinterpret_cast<void*>(GetProcAddress(u32, "SetProcessDpiAwarenessContext")))) {
            set_dpi(reinterpret_cast<HANDLE>(static_cast<std::intptr_t>(-4)));  // PER_MONITOR_AWARE_V2
        }
    }

    const HINSTANCE inst = GetModuleHandleW(nullptr);
    static bool classes_registered = false;
    if (!classes_registered) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_DBLCLKS;
        wc.lpfnWndProc = launcher_wnd_proc;
        wc.hInstance = inst;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.lpszClassName = L"arms-vr-launcher";
        RegisterClassExW(&wc);

        WNDCLASSEXW pc{};
        pc.cbSize = sizeof(pc);
        pc.style = CS_DROPSHADOW;
        pc.lpfnWndProc = popup_wnd_proc;
        pc.hInstance = inst;
        pc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        pc.lpszClassName = L"arms-vr-launcher-popup";
        RegisterClassExW(&pc);
        classes_registered = true;
    }

    LauncherState st;
    st.opts = opts;
    st.result.settings = host_settings();
    st.result.settings.vr_world_scale = kWorldScaleFixed;
    st.refresh_audio_devices();

    // Determine primary monitor DPI and work area safely.
    POINT cursor_pt{};
    GetCursorPos(&cursor_pt);
    RECT wa{0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)};
    if (HMONITOR mon = MonitorFromPoint(cursor_pt, MONITOR_DEFAULTTOPRIMARY)) {
        MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(mon, &mi)) wa = mi.rcWork;
    }
    const int raw_dpi = query_window_dpi(nullptr);
    st.dpi = clamp_dpi_to_work_area(raw_dpi, wa);
    st.create_fonts();

    const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    const DWORD ex_style = WS_EX_APPWINDOW;
    RECT wr{0, 0, st.S(kClientW), st.S(kClientH)};
    adjust_rect_for_dpi(wr, style, ex_style, raw_dpi);
    const int outer_w = wr.right - wr.left;
    const int outer_h = wr.bottom - wr.top;
    const int pos_x = wa.left + std::max<int>(0, ((wa.right - wa.left) - outer_w) / 2);
    const int pos_y = wa.top + std::max<int>(0, ((wa.bottom - wa.top) - outer_h) / 2);

    st.hwnd = CreateWindowExW(ex_style, L"arms-vr-launcher", L"ARMS \u2014 PC VR Launcher", style, pos_x, pos_y,
                              outer_w, outer_h, nullptr, nullptr, inst, &st);
    if (!st.hwnd) {
        st.destroy_fonts();
        return {};
    }

    // Re-sync with exact per-window DPI if the window landed on a secondary DPI monitor.
    const int win_dpi = query_window_dpi(st.hwnd);
    const int clamped_win_dpi = clamp_dpi_to_work_area(win_dpi, wa);
    if (clamped_win_dpi != st.dpi) {
        st.dpi = clamped_win_dpi;
        st.create_fonts();
        RECT nwr{0, 0, st.S(kClientW), st.S(kClientH)};
        adjust_rect_for_dpi(nwr, style, ex_style, win_dpi);
        const int nw = nwr.right - nwr.left;
        const int nh = nwr.bottom - nwr.top;
        SetWindowPos(st.hwnd, nullptr, wa.left + std::max<int>(0, ((wa.right - wa.left) - nw) / 2),
                     wa.top + std::max<int>(0, ((wa.bottom - wa.top) - nh) / 2), nw, nh, SWP_NOZORDER);
    }

    const BOOL dark_bar = TRUE;
    DwmSetWindowAttribute(st.hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark_bar, sizeof(dark_bar));
    const COLORREF cap_col = kColHeaderBg.cref();
    DwmSetWindowAttribute(st.hwnd, 35 /* DWMWA_CAPTION_COLOR */, &cap_col, sizeof(cap_col));
    const COLORREF bd_col = kColYellow.cref();
    DwmSetWindowAttribute(st.hwnd, 34 /* DWMWA_BORDER_COLOR */, &bd_col, sizeof(bd_col));

    ShowWindow(st.hwnd, SW_SHOW);
    UpdateWindow(st.hwnd);
    SetForegroundWindow(st.hwnd);
    SetFocus(st.hwnd);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    return st.result;
}

}  // namespace armsvr

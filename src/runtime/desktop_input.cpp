#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "runtime/desktop_input.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <mutex>

#include <windows.h>

namespace armsvr {
namespace {

std::atomic<std::uint64_t> g_keys[4]{};
std::atomic<bool> g_xinput_enabled{true};

bool key_down(std::uint32_t vk) {
    if (vk >= 256) return false;
    return (g_keys[vk >> 6].load(std::memory_order_relaxed) >> (vk & 63)) & 1ull;
}

void add_stick_digital(DesktopPadState& s) {
    constexpr std::int32_t kThresh = 16384;
    if (s.lx < -kThresh) s.buttons |= hid::kBtnStickLLeft;
    if (s.lx > kThresh) s.buttons |= hid::kBtnStickLRight;
    if (s.ly > kThresh) s.buttons |= hid::kBtnStickLUp;
    if (s.ly < -kThresh) s.buttons |= hid::kBtnStickLDown;
    if (s.rx < -kThresh) s.buttons |= hid::kBtnStickRLeft;
    if (s.rx > kThresh) s.buttons |= hid::kBtnStickRRight;
    if (s.ry > kThresh) s.buttons |= hid::kBtnStickRUp;
    if (s.ry < -kThresh) s.buttons |= hid::kBtnStickRDown;
}

struct XInputGamepad {
    std::uint16_t wButtons;
    std::uint8_t bLeftTrigger;
    std::uint8_t bRightTrigger;
    std::int16_t sThumbLX;
    std::int16_t sThumbLY;
    std::int16_t sThumbRX;
    std::int16_t sThumbRY;
};
struct XInputState {
    std::uint32_t dwPacketNumber;
    XInputGamepad Gamepad;
};
using XInputGetStateFn = DWORD(WINAPI*)(DWORD, XInputState*);

XInputGetStateFn resolve_xinput() {
    static std::once_flag once;
    static XInputGetStateFn fn = nullptr;
    std::call_once(once, [] {
        HMODULE mod = LoadLibraryW(L"xinput1_4.dll");
        if (!mod) mod = LoadLibraryW(L"xinput9_1_0.dll");
        if (mod) fn = reinterpret_cast<XInputGetStateFn>(GetProcAddress(mod, "XInputGetState"));
    });
    return fn;
}

std::int32_t scale_axis(std::int16_t raw, std::int32_t deadzone) {
    const std::int32_t v = raw == -32768 ? -32767 : static_cast<std::int32_t>(raw);
    const std::int32_t av = std::abs(v);
    if (av <= deadzone) return 0;
    const double norm = static_cast<double>(av - deadzone) / static_cast<double>(32767 - deadzone);
    const std::int32_t scaled = static_cast<std::int32_t>(std::lround(std::min(1.0, norm) * hid::kStickMax));
    return v < 0 ? -scaled : scaled;
}

}  // namespace

void desktop_input_key(std::uint32_t vk, bool down) {
    if (vk >= 256) return;
    const std::uint64_t bit = 1ull << (vk & 63);
    if (down) g_keys[vk >> 6].fetch_or(bit, std::memory_order_relaxed);
    else g_keys[vk >> 6].fetch_and(~bit, std::memory_order_relaxed);
}

void desktop_input_clear_keys() {
    for (auto& w : g_keys) w.store(0, std::memory_order_relaxed);
}

void desktop_input_set_xinput_enabled(bool enabled) {
    g_xinput_enabled.store(enabled, std::memory_order_relaxed);
}

bool desktop_input_probe_xinput() {
    if (!g_xinput_enabled.load(std::memory_order_relaxed)) return false;
    const XInputGetStateFn get_state = resolve_xinput();
    if (!get_state) return false;
    XInputState xi{};
    for (DWORD u = 0; u < 4; ++u) {
        if (get_state(u, &xi) == ERROR_SUCCESS) return true;
    }
    return false;
}

std::uint64_t map_xinput_face_buttons(std::uint16_t b, ControllerStyle resolved_style) {
    std::uint64_t out = 0;
    switch (resolved_style) {
        case ControllerStyle::XboxQuest3:
            if (b & 0x1000) out |= hid::kBtnA;  // XInput A -> Switch A (letter-matched)
            if (b & 0x2000) out |= hid::kBtnB;  // XInput B -> Switch B
            if (b & 0x4000) out |= hid::kBtnX;  // XInput X -> Switch X
            if (b & 0x8000) out |= hid::kBtnY;  // XInput Y -> Switch Y
            break;
        case ControllerStyle::PlayStation:
            if (b & 0x1000) out |= hid::kBtnA;  // Cross (bottom) -> A Confirm
            if (b & 0x2000) out |= hid::kBtnB;  // Circle (right) -> B Back
            if (b & 0x8000) out |= hid::kBtnX;  // Triangle (top) -> X
            if (b & 0x4000) out |= hid::kBtnY;  // Square (left) -> Y
            break;
        case ControllerStyle::Nintendo:
        case ControllerStyle::Auto:
        default:
            if (b & 0x2000) out |= hid::kBtnA;  // Physical right -> Switch A
            if (b & 0x1000) out |= hid::kBtnB;  // Physical bottom -> Switch B
            if (b & 0x8000) out |= hid::kBtnX;  // Physical top -> Switch X
            if (b & 0x4000) out |= hid::kBtnY;  // Physical left -> Switch Y
            break;
    }
    return out;
}

std::uint64_t map_touch_face_buttons(bool right_a, bool right_b, bool left_x, bool left_y,
                                     ControllerStyle resolved_style) {
    std::uint64_t out = 0;
    switch (resolved_style) {
        case ControllerStyle::Nintendo:
            if (right_b) out |= hid::kBtnA;  // Physical upper-outer on right Touch
            if (right_a) out |= hid::kBtnB;  // Physical lower-inner on right Touch
            if (left_y) out |= hid::kBtnX;   // Physical upper-outer on left Touch
            if (left_x) out |= hid::kBtnY;   // Physical lower-inner on left Touch
            break;
        case ControllerStyle::PlayStation:
            if (right_a) out |= hid::kBtnA;
            if (right_b) out |= hid::kBtnB;
            if (left_y) out |= hid::kBtnX;
            if (left_x) out |= hid::kBtnY;
            break;
        case ControllerStyle::XboxQuest3:
        case ControllerStyle::Auto:
        default:
            if (right_a) out |= hid::kBtnA;  // Touch A -> Switch A
            if (right_b) out |= hid::kBtnB;  // Touch B -> Switch B
            if (left_x) out |= hid::kBtnX;   // Touch X -> Switch X
            if (left_y) out |= hid::kBtnY;   // Touch Y -> Switch Y
            break;
    }
    return out;
}

DesktopPadState desktop_input_keyboard_state() {
    DesktopPadState s;
    std::int32_t sx = 0, sy = 0;
    if (key_down('A')) sx -= 1;
    if (key_down('D')) sx += 1;
    if (key_down('W')) sy += 1;
    if (key_down('S')) sy -= 1;
    if (sx != 0 && sy != 0) {
        const std::int32_t diag = static_cast<std::int32_t>(std::lround(hid::kStickMax * 0.70710678f));
        s.lx = sx * diag;
        s.ly = sy * diag;
    } else {
        s.lx = sx * hid::kStickMax;
        s.ly = sy * hid::kStickMax;
    }

    if (key_down(VK_LEFT)) s.buttons |= hid::kBtnLeft;
    if (key_down(VK_UP)) s.buttons |= hid::kBtnUp;
    if (key_down(VK_RIGHT)) s.buttons |= hid::kBtnRight;
    if (key_down(VK_DOWN)) s.buttons |= hid::kBtnDown;

    if (key_down(VK_RETURN) || key_down('J')) s.buttons |= hid::kBtnA;
    if (key_down(VK_BACK) || key_down('K')) s.buttons |= hid::kBtnB;
    if (key_down('U')) s.buttons |= hid::kBtnX;
    if (key_down('I')) s.buttons |= hid::kBtnY;

    if (key_down('Q')) s.buttons |= hid::kBtnL;
    if (key_down('E')) s.buttons |= hid::kBtnR;
    if (key_down('1')) s.buttons |= hid::kBtnZL;
    if (key_down('3')) s.buttons |= hid::kBtnZR;

    if (key_down(VK_SPACE)) s.buttons |= hid::kBtnPlus;
    if (key_down(VK_TAB) || key_down('2')) s.buttons |= hid::kBtnMinus;

    if (key_down(VK_SHIFT) || key_down('F')) s.buttons |= hid::kBtnStickL;
    if (key_down(VK_CONTROL) || key_down('R')) s.buttons |= hid::kBtnStickR;

    add_stick_digital(s);
    return s;
}

DesktopPadState desktop_input_poll() {
    DesktopPadState s = desktop_input_keyboard_state();
    if (g_xinput_enabled.load(std::memory_order_relaxed))
    if (const XInputGetStateFn get_state = resolve_xinput()) {
        XInputState xi{};
        for (DWORD u = 0; u < 4; ++u) {
            if (get_state(u, &xi) == ERROR_SUCCESS) {
                const auto b = xi.Gamepad.wButtons;
                if (b & 0x0001) s.buttons |= hid::kBtnUp;
                if (b & 0x0002) s.buttons |= hid::kBtnDown;
                if (b & 0x0004) s.buttons |= hid::kBtnLeft;
                if (b & 0x0008) s.buttons |= hid::kBtnRight;
                if (b & 0x0010) s.buttons |= hid::kBtnPlus;
                if (b & 0x0020) s.buttons |= hid::kBtnMinus;
                if (b & 0x0040) s.buttons |= hid::kBtnStickL;
                if (b & 0x0080) s.buttons |= hid::kBtnStickR;
                if (b & 0x0100) s.buttons |= hid::kBtnL;
                if (b & 0x0200) s.buttons |= hid::kBtnR;
                const ControllerStyle style = resolve_controller_style(host_controller_style(), false, true);
                s.buttons |= map_xinput_face_buttons(b, style);
                if (xi.Gamepad.bLeftTrigger > 30) s.buttons |= hid::kBtnZL;
                if (xi.Gamepad.bRightTrigger > 30) s.buttons |= hid::kBtnZR;

                s.lx = std::clamp(s.lx + scale_axis(xi.Gamepad.sThumbLX, 7849), -hid::kStickMax, hid::kStickMax);
                s.ly = std::clamp(s.ly + scale_axis(xi.Gamepad.sThumbLY, 7849), -hid::kStickMax, hid::kStickMax);
                s.rx = std::clamp(s.rx + scale_axis(xi.Gamepad.sThumbRX, 8689), -hid::kStickMax, hid::kStickMax);
                s.ry = std::clamp(s.ry + scale_axis(xi.Gamepad.sThumbRY, 8689), -hid::kStickMax, hid::kStickMax);
                add_stick_digital(s);
                break;
            }
        }
    }
    static const std::uint64_t sim_start = []() -> std::uint64_t {
        const char* e = std::getenv("ARMSVR_TEST_INPUT");
        if (!e || !e[0] || e[0] == '0') return 0;
        const unsigned long long v = std::strtoull(e, nullptr, 10);
        return v > 1 ? static_cast<std::uint64_t>(v) : 2500;
    }();
    if (sim_start) {
        static std::uint64_t tick = 0;
        ++tick;
        if (tick >= sim_start) {
            const std::uint64_t phase = (tick - sim_start) % 180;
            if (phase < 15) s.buttons |= hid::kBtnL | hid::kBtnR;
            else if (phase >= 45 && phase < 60) s.buttons |= hid::kBtnA;
            else if (phase >= 90 && phase < 105) s.buttons |= hid::kBtnPlus;
            else if (phase >= 135 && phase < 150) { s.lx = hid::kStickMax; add_stick_digital(s); }
        }
    }
    return s;
}

}  // namespace armsvr

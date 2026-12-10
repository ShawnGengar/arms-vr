#pragma once
// Host desktop input state (Win32 keyboard + optional XInput gamepad) fed into nn::hid.
#include <cstdint>

#include "runtime/host_settings.h"

namespace armsvr {
namespace hid {

// Switch nn::hid::NpadButton bitmask.
constexpr std::uint64_t kBtnA = 1ull << 0;
constexpr std::uint64_t kBtnB = 1ull << 1;
constexpr std::uint64_t kBtnX = 1ull << 2;
constexpr std::uint64_t kBtnY = 1ull << 3;
constexpr std::uint64_t kBtnStickL = 1ull << 4;
constexpr std::uint64_t kBtnStickR = 1ull << 5;
constexpr std::uint64_t kBtnL = 1ull << 6;
constexpr std::uint64_t kBtnR = 1ull << 7;
constexpr std::uint64_t kBtnZL = 1ull << 8;
constexpr std::uint64_t kBtnZR = 1ull << 9;
constexpr std::uint64_t kBtnPlus = 1ull << 10;
constexpr std::uint64_t kBtnMinus = 1ull << 11;
constexpr std::uint64_t kBtnLeft = 1ull << 12;
constexpr std::uint64_t kBtnUp = 1ull << 13;
constexpr std::uint64_t kBtnRight = 1ull << 14;
constexpr std::uint64_t kBtnDown = 1ull << 15;
constexpr std::uint64_t kBtnStickLLeft = 1ull << 16;
constexpr std::uint64_t kBtnStickLUp = 1ull << 17;
constexpr std::uint64_t kBtnStickLRight = 1ull << 18;
constexpr std::uint64_t kBtnStickLDown = 1ull << 19;
constexpr std::uint64_t kBtnStickRLeft = 1ull << 20;
constexpr std::uint64_t kBtnStickRUp = 1ull << 21;
constexpr std::uint64_t kBtnStickRRight = 1ull << 22;
constexpr std::uint64_t kBtnStickRDown = 1ull << 23;

constexpr std::int32_t kStickMax = 32767;

}  // namespace hid

struct DesktopPadState {
    std::uint64_t buttons = 0;
    std::int32_t lx = 0, ly = 0, rx = 0, ry = 0;
};

void desktop_input_key(std::uint32_t vk, bool down);
void desktop_input_clear_keys();
void desktop_input_set_xinput_enabled(bool enabled);
bool desktop_input_probe_xinput();
std::uint64_t map_xinput_face_buttons(std::uint16_t xinput_buttons, ControllerStyle resolved_style);
std::uint64_t map_touch_face_buttons(bool right_a, bool right_b, bool left_x, bool left_y,
                                     ControllerStyle resolved_style);
DesktopPadState desktop_input_keyboard_state();
DesktopPadState desktop_input_poll();

// VR HID state bridge fed by game_hooks when OpenXR VR mode is active (defined in nn_hid.cpp).
void nn_hid_set_vr_active(bool active);
bool nn_hid_is_vr_active();
void nn_hid_set_vr_state(const DesktopPadState& pad, const float accel[2][3], const float dir[2][3][4],
                         const float ang_vel[2][3], const float angle[2][3], bool valid);

}  // namespace armsvr

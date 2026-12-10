#pragma once
// VR controllers -> the two structures InputSource_injectPadAndMotion (Ghidra 00c45fb4) copies
// into the game's per-player InputSource (layouts: docs/engine_map.md §1.5b).
#include <cstdint>

#include "runtime/desktop_input.h"
#include "runtime/host_settings.h"
#include "vr/xr_math.h"

namespace armsvr {

// Arg 2: copied to InputSource+0x10 (0x90 bytes) and +0xA0..+0xAC (sticks).
struct PadState {
    std::uint32_t buttons = 0;          // mask; only L|R = 0x6000 is known (FUN_003ee520)
    std::uint8_t unknown[0x8C] = {};
    float stick_l[2] = {}, stick_r[2] = {};
};
static_assert(sizeof(PadState) == 0xA0);

// Arg 3: one history sample (InputSource+0x15C, stride 0xA8). Index 0 = left hand, 1 = right hand.
// Units assumed from nn::hid: accel in g, ang_vel in rotations/s, angle in rotations, direction = device axes.
struct MotionSample {
    float accel[2][3] = {};             // +0x00 (InputSource+0x15C)
    float direction[2][3][4] = {};      // +0x18 (+0x174) rows padded to 16 bytes
    float ang_vel[2][3] = {};           // +0x78 (+0x1D4)
    float angle[2][3] = {};             // +0x90 (+0x1EC)
};
static_assert(sizeof(MotionSample) == 0xA8);

// One controller in XR LOCAL space (XrSpaceLocation + XrSpaceVelocity of the grip pose).
struct ControllerState {
    bool valid = false;
    bool velocity_valid = false;
    Pose pose;
    Vec3 linear_velocity;   // m/s, LOCAL space
    Vec3 angular_velocity;  // rad/s, LOCAL space
    float thumb[2] = {};    // thumbstick x, y in [-1, 1]
    float trigger = 0.0f;
    float grip = 0.0f;
    bool btn_primary = false;    // Left: X, Right: A
    bool btn_secondary = false;  // Left: Y, Right: B
    bool btn_thumb = false;
    bool btn_menu = false;       // Left Menu button
};

enum class MotionMode : std::uint8_t {
    RawSixAxis = 0,    // Direct OpenXR -> SixAxis conversion (preserve controller orientation as-is)
    HybridQuest3 = 1,  // Neutralize hand tilt-to-walk, walk on Left Thumbstick, punches/grab/guard/curve from Touch
};

struct HybridMotionState {
    bool punch_active[2] = {};
    bool punch_triggered[2] = {};
    bool punch_from_trigger[2] = {};
    bool grab_active = false;
    bool guard_active = false;
    float walk_x = 0.0f;
    float walk_y = 0.0f;
    float fwd_vel[2] = {};
    float fwd_acc[2] = {};
};

// Turns poses and velocities into the accelerometer/gyro readings a Joy-Con would produce.
class MotionConverter {
public:
    explicit MotionConverter(MotionMode mode = MotionMode::RawSixAxis) : mode_(mode) {}

    void set_mode(MotionMode mode) { mode_ = mode; }
    MotionMode mode() const { return mode_; }

    void update(const ControllerState (&hands)[2], float dt, MotionSample& out);
    void update_hybrid(const ControllerState (&hands)[2], float dt, float head_yaw_rad, MotionSample& out,
                       HybridMotionState* debug_state = nullptr, bool trigger_punch_fallback = true);

private:
    MotionMode mode_ = MotionMode::RawSixAxis;
    Vec3 prev_pos_[2];
    Vec3 prev_velocity_[2];
    Vec3 angle_[2];
    float punch_hold_[2] = {};
    float punch_curve_window_[2] = {};
    float recent_thrust_[2] = {};
    bool punch_rearm_[2] = {true, true};
    bool trigger_latched_[2] = {};
    bool has_prev_[2] = {};
};

PadState pad_from_controllers(const ControllerState (&hands)[2], bool guard_active = false);
DesktopPadState desktop_pad_from_controllers(const ControllerState (&hands)[2], ControllerStyle resolved_style,
                                             bool guard_active = false, bool first_person_combat = false);

}  // namespace armsvr

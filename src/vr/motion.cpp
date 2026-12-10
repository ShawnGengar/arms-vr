#include "vr/motion.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace armsvr {
namespace {

constexpr float kGravity = 9.80665f;  // m/s^2
constexpr float kRadToRot = 1.0f / (2.0f * std::numbers::pi_v<float>);
constexpr Mat33 kXrToGame = {1, 0, 0, 0, 1, 0, 0, 0, 1};

void store(float (&dst)[3], const Vec3& v) {
    const Vec3 r = mul(kXrToGame, v);
    dst[0] = r.x;
    dst[1] = r.y;
    dst[2] = r.z;
}

void store_direction_matrix(float (&dst)[3][4], const Mat33& r) {
    // InputSource+0x174 stores the 3x3 device->world rotation matrix in ROW-MAJOR order
    // (row = world axis X/Y/Z, col = device axis X/Y/Z, padded to 4 floats per row).
    for (int row = 0; row < 3; ++row) {
        dst[row][0] = r[row * 3 + 0];
        dst[row][1] = r[row * 3 + 1];
        dst[row][2] = r[row * 3 + 2];
        dst[row][3] = 0.0f;
    }
}

Mat33 mul_mat33(const Mat33& a, const Mat33& b) {
    Mat33 o{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            o[r * 3 + c] = a[r * 3 + 0] * b[0 + c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    return o;
}

// ARMS Thumbs-Up Grip resting bases in InputSource (game) space, verified directly against ARMS's
// motion-tilt reader f_832bcb0 (+180/pi for Left, -180/pi for Right; -stick.x / +stick.y convention)
// and punch-curve reader f_832c66c (+ang_vel.x for Left, -ang_vel.x for Right; +dot(u_dev, w)):
//   Left  Joy-Con (det = +1): col0 = (0, 0, +1), col1 = (+1, 0, 0), col2 = (0, +1, 0)
//   Right Joy-Con (det = +1): col0 = (0, 0, -1), col1 = (-1, 0, 0), col2 = (0, +1, 0)
// With world_tilt = rot_x(-walk_y * a) * rot_z(-walk_x * a):
//   - Both hands keep col2 = +Y at rest (dir[1][2] = 1.0 >= 0.9 for MotionCalib_isHeldStill)
//   - Forward (+walk_y) -> dir_L[1][0] = +sin > 0, dir_R[1][0] = -sin < 0 -> BOTH give +tilt_y (forward)
//   - Right   (+walk_x) -> dir_L[1][1] = -sin < 0, dir_R[1][1] = +sin > 0 -> BOTH give -tilt_x (right, matching -stick.x)
//   - Guard   (L roll -0.82, R roll +0.82) -> L inward right (-), R inward left (+), matching ARMS guard check.
constexpr Mat33 kThumbsUpLeft = {
    0.0f,  1.0f, 0.0f,
    0.0f,  0.0f, 1.0f,
    1.0f,  0.0f, 0.0f,
};
constexpr Mat33 kThumbsUpRight = {
    0.0f, -1.0f, 0.0f,
    0.0f,  0.0f, 1.0f,
   -1.0f,  0.0f, 0.0f,
};

Mat33 rot_x(float a) {
    const float c = std::cos(a), s = std::sin(a);
    return {1, 0, 0, 0, c, -s, 0, s, c};
}

Mat33 rot_z(float a) {
    const float c = std::cos(a), s = std::sin(a);
    return {c, -s, 0, s, c, 0, 0, 0, 1};
}

Vec3 rotate_y(const Vec3& v, float yaw_rad) {
    const float c = std::cos(yaw_rad), s = std::sin(yaw_rad);
    // Convert world/local vector into head-yaw-aligned coordinates (local = R_y(-yaw) * v).
    return {v.x * c - v.z * s, v.y, v.x * s + v.z * c};
}

float apply_deadzone(float v, float dz) {
    const float av = std::fabs(v);
    if (av <= dz) return 0.0f;
    const float scaled = std::min(1.0f, (av - dz) / (1.0f - dz));
    return v < 0.0f ? -scaled : scaled;
}

std::int32_t stick_float_to_s16(float v) {
    return static_cast<std::int32_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * static_cast<float>(hid::kStickMax)));
}

void add_stick_digital_bits(DesktopPadState& s) {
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

}  // namespace

void MotionConverter::update(const ControllerState (&hands)[2], float dt, MotionSample& out) {
    if (mode_ == MotionMode::HybridQuest3) {
        update_hybrid(hands, dt, 0.0f, out, nullptr);
        return;
    }
    out = {};
    for (int h = 0; h < 2; ++h) {
        const ControllerState& c = hands[h];
        if (!c.valid || dt <= 0.0f) {
            has_prev_[h] = false;
            continue;
        }
        const Mat33 r = quat_to_mat33(c.pose.orientation);  // device -> LOCAL
        const Mat33 rt = transpose(r);                      // LOCAL -> device

        // Accelerometer = specific force in device axes: (a - g_vector) / g, which reads +1 g "up" at rest.
        Vec3 a{};
        if (has_prev_[h])
            a = {(c.linear_velocity.x - prev_velocity_[h].x) / dt, (c.linear_velocity.y - prev_velocity_[h].y) / dt,
                 (c.linear_velocity.z - prev_velocity_[h].z) / dt};
        prev_velocity_[h] = c.linear_velocity;
        has_prev_[h] = true;
        store(out.accel[h], mul(rt, {a.x / kGravity, a.y / kGravity + 1.0f, a.z / kGravity}));

        const Vec3 w = mul(rt, c.angular_velocity);
        const Vec3 w_rot{w.x * kRadToRot, w.y * kRadToRot, w.z * kRadToRot};
        store(out.ang_vel[h], w_rot);
        angle_[h] = {angle_[h].x + w_rot.x * dt, angle_[h].y + w_rot.y * dt, angle_[h].z + w_rot.z * dt};
        store(out.angle[h], angle_[h]);
        store_direction_matrix(out.direction[h], r);
    }
}

void MotionConverter::update_hybrid(const ControllerState (&hands)[2], float dt, float head_yaw_rad, MotionSample& out,
                                    HybridMotionState* debug_state, bool trigger_punch_fallback) {
    out = {};
    if (debug_state) *debug_state = {};

    const float safe_dt = (dt > 1e-4f && dt < 0.25f) ? dt : (1.0f / 90.0f);
    const float walk_x = apply_deadzone(hands[0].thumb[0], 0.16f);
    const float walk_y = apply_deadzone(hands[0].thumb[1], 0.16f);

    bool punch_trig[2] = {false, false};
    bool punch_from_trig[2] = {false, false};
    float fwd_vel[2] = {0.0f, 0.0f};
    float fwd_acc[2] = {0.0f, 0.0f};

    // 1. Sample velocities & accelerations first so guard gesture check knows whether hands are stationary.
    for (int h = 0; h < 2; ++h) {
        const ControllerState& c = hands[h];
        if (!c.valid || dt <= 0.0f) {
            has_prev_[h] = false;
            punch_rearm_[h] = true;
            continue;
        }
        Vec3 vel = c.linear_velocity;
        if (!c.velocity_valid && has_prev_[h]) {
            vel = {(c.pose.position.x - prev_pos_[h].x) / safe_dt,
                   (c.pose.position.y - prev_pos_[h].y) / safe_dt,
                   (c.pose.position.z - prev_pos_[h].z) / safe_dt};
        }
        Vec3 acc{};
        if (has_prev_[h]) {
            acc = {(vel.x - prev_velocity_[h].x) / safe_dt,
                   (vel.y - prev_velocity_[h].y) / safe_dt,
                   (vel.z - prev_velocity_[h].z) / safe_dt};
        }
        prev_pos_[h] = c.pose.position;
        prev_velocity_[h] = vel;
        has_prev_[h] = true;

        // Head-aligned forward thrust (-Z in OpenXR LOCAL after undoing head yaw).
        const Vec3 vel_rel = rotate_y(vel, head_yaw_rad);
        const Vec3 acc_rel = rotate_y(acc, head_yaw_rad);
        fwd_vel[h] = -vel_rel.z;
        fwd_acc[h] = -acc_rel.z;
    }

    // 2. Guard trigger:
    //    Exclusively bound to Left Thumbstick Click (L3 / hands[0].btn_thumb).
    //    Automatic inward hand-gesture guard and dual-Grip guard are completely disabled to prevent
    //    false triggers while fighting and keep Grip buttons free.
    const bool guard_active = hands[0].btn_thumb;

    // 3. Clean single-punch & dual-hand grab detection with re-arm gating (no retraction false triggers),
    //    plus optional Trigger (ZL/ZR) fallback so players can also throw punches/grabs with triggers.
    constexpr float kPunchHoldSec = 0.105f;     // ~6-7 game frames at 60 Hz (crisp detection + fast combo re-arm)
    constexpr float kPunchCurveSec = 0.950f;    // post-throw flight window for sharp wrist-roll/yaw curving
    constexpr float kGrabWindowSec = 0.125f;
    for (int h = 0; h < 2; ++h) {
        recent_thrust_[h] = std::max(0.0f, recent_thrust_[h] - safe_dt);
        punch_hold_[h] = std::max(0.0f, punch_hold_[h] - safe_dt);
        punch_curve_window_[h] = std::max(0.0f, punch_curve_window_[h] - safe_dt);

        const bool trig_now = trigger_latched_[h] ? (hands[h].trigger > 0.35f) : (hands[h].trigger > 0.55f);
        const bool trig_rising = trig_now && !trigger_latched_[h];
        trigger_latched_[h] = trig_now;

        if (guard_active) {
            punch_hold_[h] = 0.0f;
            punch_curve_window_[h] = 0.0f;
            recent_thrust_[h] = 0.0f;
            punch_rearm_[h] = true;
            continue;
        }

        if (trigger_punch_fallback && trig_rising) {
            recent_thrust_[h] = kGrabWindowSec;
            punch_hold_[h] = kPunchHoldSec;
            punch_curve_window_[h] = kPunchCurveSec;
            punch_trig[h] = true;
            punch_from_trig[h] = true;
        }

        if (!hands[h].valid || dt <= 0.0f) continue;

        // Re-arm promptly once the thrust hold ends and hand velocity slows or begins retracting.
        if (punch_hold_[h] <= 0.0f && (fwd_vel[h] < 0.28f || fwd_acc[h] < -2.0f)) {
            punch_rearm_[h] = true;
        }

        // Support both straight jabs and angled hooks: allow horizontal swing speed to contribute when
        // there is clear forward intent (fwd_vel > 0.18 m/s), while still rejecting pure sideways/retraction motion.
        const Vec3 vel_rel_h = rotate_y(prev_velocity_[h], head_yaw_rad);
        const float horiz_speed = std::hypot(vel_rel_h.x, vel_rel_h.z);
        const float eff_vel = (fwd_vel[h] > 0.18f) ? std::max(fwd_vel[h], horiz_speed * 0.85f) : fwd_vel[h];

        const bool fast_thrust = (eff_vel > 0.45f && fwd_vel[h] > 0.18f);
        const bool crisp_jab = (eff_vel > 0.22f && fwd_vel[h] > 0.15f && fwd_acc[h] > 3.8f);
        if (punch_rearm_[h] && (fast_thrust || crisp_jab)) {
            punch_rearm_[h] = false;
            recent_thrust_[h] = kGrabWindowSec;
            punch_hold_[h] = kPunchHoldSec;
            punch_curve_window_[h] = kPunchCurveSec;
            punch_trig[h] = true;
            punch_from_trig[h] = false;
        }
    }

    const bool grab_active = !guard_active && (recent_thrust_[0] > 0.0f && recent_thrust_[1] > 0.0f);
    if (grab_active && (punch_trig[0] || punch_trig[1])) {
        punch_hold_[0] = std::max(punch_hold_[0], kPunchHoldSec);
        punch_hold_[1] = std::max(punch_hold_[1], kPunchHoldSec);
    }

    if (debug_state) {
        debug_state->walk_x = walk_x;
        debug_state->walk_y = walk_y;
        debug_state->guard_active = guard_active;
        debug_state->grab_active = grab_active;
        for (int h = 0; h < 2; ++h) {
            debug_state->punch_active[h] = (punch_hold_[h] > 0.0f);
            debug_state->punch_triggered[h] = punch_trig[h];
            debug_state->punch_from_trigger[h] = punch_from_trig[h];
            debug_state->fwd_vel[h] = fwd_vel[h];
            debug_state->fwd_acc[h] = fwd_acc[h];
        }
    }

    for (int h = 0; h < 2; ++h) {
        const ControllerState& c = hands[h];
        // Distinct Left/Right Joy-Con Thumbs-Up bases matching f_832bcb0 (+180/pi L, -180/pi R)
        // with zero X/Y cross-talk and col2 strictly upright (+Y) at rest (dir[1][2] = 1.0 >= 0.9).
        const Mat33& rest_dir = (h == 0) ? kThumbsUpLeft : kThumbsUpRight;

        if (!c.valid || dt <= 0.0f) {
            // Keep valid Thumbs-Up Grip sensors when a hand pose is momentarily untracked
            // so MotionCalib stays in Thumbs-Up Motion mode, L3 Guard still works, and Trigger punches still fire.
            const Mat33 fallback_dir =
                guard_active ? mul_mat33(rot_z((h == 0) ? -0.95f : 0.95f), rest_dir) : rest_dir;
            store_direction_matrix(out.direction[h], fallback_dir);
            Vec3 accel_dev = mul(transpose(fallback_dir), {0.0f, -1.0f, 0.0f});
            if (!guard_active && (punch_hold_[h] > 0.0f || punch_trig[h])) {
                const float mag = grab_active ? 5.2f : 4.8f;
                accel_dev.x += (h == 0) ? -mag : +mag;
            }
            store(out.accel[h], accel_dev);
            continue;
        }

        const Mat33 real_r = quat_to_mat33(c.pose.orientation);
        const Vec3 up_rel = rotate_y({real_r[1], real_r[4], real_r[7]}, head_yaw_rad);
        const float wrist_tilt = std::atan2(up_rel.x, std::max(0.25f, up_rel.y));  // + when tilted right

        // Neutralize real-world controller tilt-to-walk: start from ARMS Thumbs-Up Grip,
        // then apply L3 Guard inward roll, left-thumbstick synthetic walk tilt, OR (during active
        // single-hand punch launch when not walking) the punching hand's real wrist roll so ARMS's
        // initial launch curve (f_832c66c reading this+0x20/0x28 during the first 8-12 frames)
        // responds immediately without causing stationary tilt-to-walk.
        float pitch = 0.0f;
        float roll = 0.0f;
        if (guard_active) {
            // Saturate f_832bcb0's 40 deg tilt range to exact -1.0 (Left inward right) & +1.0 (Right inward left).
            roll = (h == 0) ? -0.95f : 0.95f;
        } else {
            // Forward (+walk_y) pitches Joy-Con top forward (-Z); Right (+walk_x) rolls Joy-Con top right (+X).
            pitch = -walk_y * 0.65f;
            roll = -walk_x * 0.65f;
            if (!grab_active && punch_hold_[h] > 0.0f && std::fabs(walk_x) < 1e-3f && std::fabs(walk_y) < 1e-3f) {
                if (std::fabs(wrist_tilt) > 0.12f) {
                    roll = std::clamp(-wrist_tilt * 1.35f, -0.85f, 0.85f);
                }
            }
        }

        const Mat33 world_tilt = mul_mat33(rot_x(pitch), rot_z(roll));
        const Mat33 synth_dir = mul_mat33(world_tilt, rest_dir);
        const Mat33 synth_rt = transpose(synth_dir);
        store_direction_matrix(out.direction[h], synth_dir);

        // Switch/ARMS gravity baseline in world space is (0, -1, 0) -> (0, 0, -1) in Thumbs-Up device axes
        // (matching nn::hid::SixAxisSensorState upright resting accel (0, -1, 0) transformed by HandMotionPad).
        // ARMS's Thumbs-Up punch detector (f_83bd8c8, initialized by f_832b6b0 with flags |= 0x40)
        // explicitly masks out accel[1] (Y_game) and triggers on sqrt(hp_x^2 + hp_z^2) > thresh (~1.5-2.0 g).
        // Emit the thrust impulse directly on device X_game (-X_game for Left, +X_game for Right, matching
        // the real Joy-Con Thumbs-Up forward rail axis +-X_sw), which nn_hid.cpp's involution P = (-x, z, y)
        // round-trips intact to InputSource+0x15c acc[0] for all held frames.
        Vec3 accel_dev = mul(synth_rt, {0.0f, -1.0f, 0.0f});
        if (!guard_active && (punch_hold_[h] > 0.0f || punch_trig[h])) {
            const float mag = grab_active ? 5.2f : std::clamp(4.4f + std::max(0.0f, fwd_vel[h]) * 1.0f, 4.4f, 6.2f);
            accel_dev.x += (h == 0) ? -mag : +mag;
        }
        store(out.accel[h], accel_dev);

        // Curve extended punches via controller wrist roll (around forward -Z -> Joy-Con ang_vel.x)
        // and wrist yaw (around vertical +Y -> Joy-Con ang_vel.z), verified against ARMS f_832c66c:
        //   - Roll branch (0832c870..0832c888): BOTH Left (x22=0) and Right (x22=1) use +ang_vel.x * 6.0 * 0.85
        //     (< 0 curves RIGHT, > 0 curves LEFT).
        //   - Yaw branch  (0832c890..0832c8a4): BOTH hands use dot(u_dev, w) = +ang_vel.z * 6.0
        //     (< 0 curves RIGHT, > 0 curves LEFT).
        //   - Integration (0832c8c8): ARMS scales each 200 Hz IMU sample by 0.01 (requires count >= 3 per 60 Hz
        //     tick, delivered by nn_hid.cpp's 200 Hz ring). Calibrate gain to 2.0x during punch_curve_window_
        //     plus sustained wrist-roll tilt steering (zero impact on walking) for crisp, controllable curves.
        if (guard_active) {
            store(out.ang_vel[h], {0.0f, 0.0f, 0.0f});
            store(out.angle[h], angle_[h]);
        } else {
            const Vec3 w_dev = mul(transpose(real_r), c.angular_velocity);
            const bool in_curve = (punch_curve_window_[h] > 0.0f);
            const float dz = in_curve ? 0.06f : 0.25f;
            const float gain = in_curve ? 2.0f : 0.85f;
            auto filter_w = [&](float w) -> float {
                const float aw = std::fabs(w);
                if (aw <= dz) return 0.0f;
                const float mag = (aw - dz) * gain;
                return w < 0.0f ? -mag : mag;
            };
            // Rolling Touch controller clockwise (top tilts right) has w_dev.z < 0 (around +Z back axis),
            // matching f_832c66c's +ang_vel.x < 0 -> curve RIGHT for BOTH Left and Right hands.
            float roll_rad = filter_w(w_dev.z);
            if (in_curve && std::fabs(wrist_tilt) > 0.14f) {
                const float tilt_sign = wrist_tilt > 0.0f ? 1.0f : -1.0f;
                const float tilt_mag = std::min(1.0f, (std::fabs(wrist_tilt) - 0.14f) / 0.65f);
                // Tilting top RIGHT (+wrist_tilt) injects negative ang_vel.x -> curves RIGHT continuously.
                roll_rad += -tilt_sign * tilt_mag * 2.8f;
            }
            // Yawing Touch controller right (clockwise from above) has w_dev.y < 0 -> ang_vel.z < 0 -> curve RIGHT.
            const float yaw_rad = filter_w(w_dev.y);
            const Vec3 w_rot{roll_rad * kRadToRot, 0.0f, yaw_rad * kRadToRot};
            store(out.ang_vel[h], w_rot);
            angle_[h] = {angle_[h].x + w_rot.x * safe_dt, 0.0f, angle_[h].z + w_rot.z * safe_dt};
            store(out.angle[h], angle_[h]);
        }
    }
}

PadState pad_from_controllers(const ControllerState (&hands)[2], bool guard_active) {
    PadState p;
    if (!guard_active) {
        for (int i = 0; i < 2; ++i) {
            p.stick_l[i] = std::clamp(hands[0].thumb[i], -1.0f, 1.0f);
            p.stick_r[i] = std::clamp(hands[1].thumb[i], -1.0f, 1.0f);
        }
    }
    if (hands[0].trigger > 0.45f && hands[1].trigger > 0.45f) p.buttons |= 0x6000u;  // L | R (Rush)
    return p;
}

DesktopPadState desktop_pad_from_controllers(const ControllerState (&hands)[2], ControllerStyle resolved_style,
                                             bool guard_active, bool first_person_combat) {
    DesktopPadState s{};
    // While L3 Guard is held, zero analog sticks so accidental thumbstick deflection during L3 click
    // never triggers f_832bcb0's stick override (0832c350..0832c474) that would overwrite inward Guard tilt.
    if (!guard_active) {
        s.lx = stick_float_to_s16(apply_deadzone(hands[0].thumb[0], 0.14f));
        s.ly = stick_float_to_s16(apply_deadzone(hands[0].thumb[1], 0.14f));
        s.rx = stick_float_to_s16(apply_deadzone(hands[1].thumb[0], 0.14f));
        s.ry = stick_float_to_s16(apply_deadzone(hands[1].thumb[1], 0.14f));
        add_stick_digital_bits(s);
    }

    if (first_person_combat) {
        // ARMS Thumbs-Up Motion (controlType=2, rodata 0x913aeb0): Jump = R (kBtnR / 0x4000), Dash = L (kBtnL / 0x2000).
        // Map Jump to Right Touch A (hands[1].btn_primary) and Dash to BOTH Left Grip and Right Grip (old Jump button).
        if (hands[0].grip > 0.60f || hands[1].grip > 0.60f) s.buttons |= hid::kBtnL;
        if (hands[1].btn_primary) s.buttons |= hid::kBtnR;
    } else {
        if (hands[0].grip > 0.60f) s.buttons |= hid::kBtnL;
        if (hands[1].grip > 0.60f) s.buttons |= hid::kBtnR;
    }
    if (hands[0].trigger > 0.40f) s.buttons |= hid::kBtnZL;
    if (hands[1].trigger > 0.40f) s.buttons |= hid::kBtnZR;
    if (hands[0].btn_thumb) s.buttons |= hid::kBtnStickL;
    if (hands[1].btn_thumb) s.buttons |= hid::kBtnStickR;
    if (hands[0].btn_menu || hands[1].btn_menu) s.buttons |= hid::kBtnPlus;

    // Suppress Touch A from face buttons during FirstPerson6Dof combat so pressing A strictly Jumps (kBtnR)
    // without also firing Thumbs-Up's Target Switch bit (act[5] = A|B|X|Y). Cinema2D menus keep A -> kBtnA.
    const bool face_right_a = first_person_combat ? false : hands[1].btn_primary;
    s.buttons |= map_touch_face_buttons(face_right_a, hands[1].btn_secondary, hands[0].btn_primary,
                                        hands[0].btn_secondary, resolved_style);
    return s;
}

}  // namespace armsvr

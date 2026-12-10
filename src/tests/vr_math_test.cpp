#include <algorithm>
#include <cmath>
#include <numbers>

#include "tests/check.h"
#include "vr/motion.h"
#include "vr/xr_math.h"
#ifdef ARMSVR_WITH_OPENXR
#include "vr/xr_api.h"
#endif

using namespace armsvr;

static void symmetric_fov_matches_classic_perspective() {
    const float q = std::numbers::pi_v<float> / 4;  // 45 deg each side = 90 deg FOV
    PerspectiveParams p = perspective_from_fov(fov_tan_from_angles(-q, q, q, -q), 0.1f, 1000.0f);
    CHECK_NEAR(p.fovy, std::numbers::pi_v<float> / 2);
    CHECK_NEAR(p.aspect, 1.0);
    CHECK_NEAR(p.off_x, 0.0);
    CHECK_NEAR(p.off_y, 0.0);
    Mat44 m = perspective_matrix(p);
    CHECK_NEAR(m[0], 1.0);
    CHECK_NEAR(m[5], 1.0);
    CHECK_NEAR(m[2], 0.0);
    CHECK_NEAR(m[14], -1.0);
}

static void asymmetric_fov_matches_direct_frustum() {
    // Typical per-eye XR FOV: wider towards the outside.
    const FovTan t = fov_tan_from_angles(-0.95f, 0.75f, 0.85f, -0.90f);
    const float n = 0.25f, f = 500.0f;
    Mat44 m = perspective_matrix(perspective_from_fov(t, n, f));
    const float l = n * t.left, r = n * t.right, b = n * t.down, u = n * t.up;
    CHECK_NEAR(m[0], 2 * n / (r - l));
    CHECK_NEAR(m[2], (r + l) / (r - l));
    CHECK_NEAR(m[5], 2 * n / (u - b));
    CHECK_NEAR(m[6], (u + b) / (u - b));
    CHECK_NEAR(m[10], -(f + n) / (f - n));
    CHECK_NEAR(m[11], -2 * f * n / (f - n));
}

static void eye_view_composes_game_camera_and_eye() {
    // Game camera at (10, 0, 0) looking down -Z: its view matrix is a pure translation by -10 on x.
    Pose cam;
    cam.position = {10, 0, 0};
    const Mat34 game_view = inverse_rigid(pose_to_mat34(cam));
    Pose eye;
    eye.position = {-0.032f, 0.0f, 0.0f};  // left eye, 64 mm IPD
    const Mat34 v = eye_view_matrix(game_view, eye, 100.0f);  // 100 game units per metre
    const Mat34 eye_world = inverse_rigid(v);
    CHECK_NEAR(eye_world[3], 10 - 3.2);
    CHECK_NEAR(eye_world[7], 0.0);
    CHECK_NEAR(eye_world[11], 0.0);
    CHECK_NEAR(v[0], 1.0);  // no rotation added

    // Rotation: 90 deg yaw of the eye turns the camera's -Z forward into -X.
    const float s = std::sqrt(0.5f);
    eye = {};
    eye.orientation = {0, s, 0, s};
    const Mat34 w = inverse_rigid(eye_view_matrix(game_view, eye, 1.0f));
    CHECK_NEAR(-w[2], -1.0);  // forward = -(third column) = (-1, 0, 0)
}

static void motion_at_rest_reads_one_g_up() {
    MotionConverter mc;
    ControllerState hands[2];
    hands[0].valid = hands[1].valid = true;
    const float s = std::sqrt(0.5f);
    hands[1].pose.orientation = {s, 0, 0, s};  // right controller pitched +90 deg about X
    MotionSample out;
    mc.update(hands, 1.0f / 90, out);
    mc.update(hands, 1.0f / 90, out);
    CHECK_NEAR(out.accel[0][1], 1.0);  // upright: +1 g on Y
    CHECK_NEAR(out.accel[1][2], -1.0);  // pitched: world up is device -Z
    CHECK_NEAR(out.ang_vel[0][0], 0.0);
    CHECK_NEAR(out.direction[0][0][0], 1.0);
}

static void first_person_6dof_anchor_and_stereo_separation() {
    FirstPersonConfig cfg{};
    CHECK_NEAR(cfg.world_scale, 12.5);
    CHECK_NEAR(cfg.eye_height_m, 1.43);
    CHECK_NEAR(cfg.head_forward_offset_m, 0.33);
    CHECK_NEAR(cfg.head_clip_near_m, 0.20);

    // 3rd-person game camera pitched downward 35 deg looking at floor; anchor MUST ignore pitch/roll
    // and use strictly horizontal yaw toward rival (pitch/roll come 100% from 6DOF HMD).
    Pose cam_3p{};
    const float half_pitch = -0.3054326f;  // -35 deg / 2 around X (pitched down)
    cam_3p.orientation = {std::sin(half_pitch), 0.0f, 0.0f, std::cos(half_pitch)};
    cam_3p.position = {20.0f, 45.0f, 120.0f};

    // Fighter at (20, 24, 100) facing rival at (20, 24, -100) -> world forward is (0, 0, -1).
    FirstPersonAnchorInput in{};
    in.game_view = inverse_rigid(pose_to_mat34(cam_3p));
    in.has_fighter_anchor = true;
    in.fighter_pos = {20.0f, 24.0f, 100.0f};
    in.target_pos = {20.0f, 24.0f, -100.0f};
    const Mat34 anchor = first_person_anchor_view(in, cfg);
    const Mat34 anchor_world = inverse_rigid(anchor);
    CHECK_NEAR(anchor_world[3], 20.0);
    CHECK_NEAR(anchor_world[7], 24.0 + 1.43 * 12.5);        // fighter floor + real head eye height
    CHECK_NEAR(anchor_world[11], 100.0 - 0.33 * 12.5);      // shifted forward past skull with breathing room
    CHECK_NEAR(anchor_world[4], 0.0);                       // level horizon (+Y up, zero pitch/roll)
    CHECK_NEAR(anchor_world[5], 1.0);
    CHECK_NEAR(anchor_world[6], 0.0);
    CHECK_NEAR(-anchor_world[2], 0.0);
    CHECK_NEAR(-anchor_world[10], -1.0);                    // horizontal forward = (0, 0, -1)

    // Full 3D seated recentering subtracts head origin (X, Y, Z) AND room yaw origin so looking straight
    // ahead in the room aligns dead-center with the rival while preserving exact IPD vector & eye order.
    const Vec3 seated_origin{0.15f, 1.62f, -0.40f};
    const float room_yaw = 0.5235988f;  // user facing +30 deg left in LOCAL space
    const float h_yaw = room_yaw * 0.5f;
    const Quat room_ori{0.0f, std::sin(h_yaw), 0.0f, std::cos(h_yaw)};
    // Right vector for +30 deg yaw is (cos 30, 0, -sin 30)
    const float rx = std::cos(room_yaw), rz = -std::sin(room_yaw);
    Pose left_raw{room_ori, {seated_origin.x - 0.032f * rx, seated_origin.y + 0.05f, seated_origin.z - 0.032f * rz}};
    Pose right_raw{room_ori, {seated_origin.x + 0.032f * rx, seated_origin.y + 0.05f, seated_origin.z + 0.032f * rz}};
    const Pose left_eye = recenter_pose(left_raw, seated_origin, true, room_yaw);
    const Pose right_eye = recenter_pose(right_raw, seated_origin, true, room_yaw);
    CHECK_NEAR(pose_yaw_radians(left_eye.orientation), 0.0);
    CHECK_NEAR(pose_yaw_radians(right_eye.orientation), 0.0);
    const Mat34 lw = inverse_rigid(eye_view_matrix(anchor, left_eye, cfg.world_scale));
    const Mat34 rw = inverse_rigid(eye_view_matrix(anchor, right_eye, cfg.world_scale));
    CHECK_NEAR(rw[3] - lw[3], 0.064 * 12.5);  // right eye strictly +IPD to the right of left eye
    CHECK_NEAR(lw[3] + rw[3], 40.0);          // stereo midpoint strictly centered on fighter X = 20.0 (zero left bias)
    CHECK_NEAR(lw[7], 24.0 + (1.43 + 0.05) * 12.5);
    CHECK_NEAR(-lw[2], 0.0);                  // looking straight down -Z toward rival
    CHECK_NEAR(-lw[10], -1.0);

    // Near-plane clamp clips fighter skull while staying safely below far plane.
    CHECK_NEAR(first_person_near_plane(1.0f, 20000.0f, cfg), 0.20 * 12.5);
    CHECK_NEAR(first_person_near_plane(4.0f, 20000.0f, cfg), 4.0);

    // Asymmetric Quest 3 stereo FOVs produce mirrored opposite off_x and identical off_y.
    const FovTan fl = fov_tan_from_angles(-0.9425f, 0.6981f, 0.7679f, -0.9599f);  // L=-54, R=+40, U=+44, D=-55 deg
    const FovTan fr = fov_tan_from_angles(-0.6981f, 0.9425f, 0.7679f, -0.9599f);  // L=-40, R=+54, U=+44, D=-55 deg
    const PerspectiveParams pl = perspective_from_fov(fl, 3.2f, 20000.0f);
    const PerspectiveParams pr = perspective_from_fov(fr, 3.2f, 20000.0f);
    CHECK_NEAR(pl.off_x, -pr.off_x);
    CHECK(pl.off_x < -0.10f && pr.off_x > 0.10f);
    CHECK_NEAR(pl.off_y, pr.off_y);
    CHECK_NEAR(pl.aspect, pr.aspect);
    const FovTan fu = union_fov_tan(fl, fr);
    CHECK_NEAR(fu.left, fl.left);
    CHECK_NEAR(fu.right, fr.right);

    // Yaw extraction helper: +90 deg around +Y gives +pi/2.
    const float s = std::sqrt(0.5f);
    CHECK_NEAR(pose_yaw_radians({0, s, 0, s}), std::numbers::pi_v<float> * 0.5f);

    // Cinema2D quad centering places the upright menu at distance 2.50 m and raised y = head.y + 0.15 m.
    const Pose head_straight{{0.0f, 0.0f, 0.0f, 1.0f}, {0.10f, 1.62f, -0.30f}};
    const Pose q0 = cinema_quad_pose_from_head(head_straight, 2.50f, 0.15f);
    CHECK_NEAR(q0.position.x, 0.10);
    CHECK_NEAR(q0.position.y, 1.62 + 0.15);
    CHECK_NEAR(q0.position.z, -0.30 - 2.50);
    CHECK_NEAR(q0.orientation.w, 1.0);

    // Turned +90 deg left (facing -X): quad spawns 2.50 m along -X at raised eye height with front normal (+Z) facing +X.
    const Pose head_left{{0.0f, s, 0.0f, s}, {0.20f, 1.55f, 0.40f}};
    const Pose q1 = cinema_quad_pose_from_head(head_left, 2.50f, 0.15f);
    CHECK_NEAR(q1.position.x, 0.20 - 2.50);
    CHECK_NEAR(q1.position.y, 1.55 + 0.15);
    CHECK_NEAR(q1.position.z, 0.40);
    const Mat33 q1_rot = quat_to_mat33(q1.orientation);
    CHECK_NEAR(q1_rot[2], 1.0);   // quad +Z normal points along +X (directly back at player eyes)
    CHECK_NEAR(q1_rot[5], 0.0);
    CHECK_NEAR(q1_rot[8], 0.0);
    CHECK_NEAR(q1_rot[4], 1.0);   // strictly upright
}

static void hybrid_quest3_controls_motion_and_pad() {
    MotionConverter mc(MotionMode::HybridQuest3);
    ControllerState hands[2];
    hands[0].valid = hands[1].valid = true;

    // 1. Natural boxing stance (hands 30 cm apart with ~25 deg natural wrist inward tilt) MUST NOT auto-trigger Guard,
    // and must neutralize real hand tilt into ARMS Thumbs-Up Grip (col2 = +Y, dir[1][2] = 1.0 >= 0.9).
    hands[0].pose.position = {-0.15f, -0.10f, -0.35f};
    hands[1].pose.position = {0.15f, -0.10f, -0.35f};
    const float s25 = std::sin(0.22f), c25 = std::cos(0.22f);  // ~25 deg inward roll
    hands[0].pose.orientation = {0.0f, 0.0f, -s25, c25};       // left +Y tilted toward +X (sin 25 = 0.42 > old 0.38!)
    hands[1].pose.orientation = {0.0f, 0.0f, s25, c25};        // right +Y tilted toward -X
    MotionSample out{};
    HybridMotionState st{};
    for (int i = 0; i < 15; ++i) mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(!st.punch_active[0] && !st.punch_active[1] && !st.grab_active && !st.guard_active);
    CHECK_NEAR(out.direction[0][1][2], 1.0);   // Thumbs-Up vertical axis (MotionCalib_isHeldStill >= 0.9)
    CHECK_NEAR(out.direction[1][1][2], 1.0);
    CHECK(out.direction[0][1][1] >= -0.2f && out.direction[1][1][1] >= -0.2f);
    CHECK(std::fabs(out.direction[0][0][1] - out.direction[1][0][1]) > 0.2f);  // distinct L/R hand toe-in
    CHECK_NEAR(out.accel[0][2], -1.0);         // -1 g gravity along device Z_game (Switch -Y_sw)
    CHECK_NEAR(out.accel[1][2], -1.0);

    // 2. Left thumbstick walk axes match ARMS f_832bcb0 (+180/pi L, -180/pi R; -stick.x right, +stick.y forward).
    //    Verify all 4 cardinal directions produce identical f_832bcb0 X/Y outputs on both L and R hands!
    auto f832bcb0_tilt = [](const MotionSample& s, int h, float& out_x, float& out_y) {
        const float mul = (h == 0) ? (180.0f / std::numbers::pi_v<float>) : (-180.0f / std::numbers::pi_v<float>);
        out_x = mul * std::asin(std::clamp(s.direction[h][1][1], -1.0f, 1.0f));  // RIGHT < 0, LEFT > 0
        out_y = mul * std::asin(std::clamp(s.direction[h][1][0], -1.0f, 1.0f));  // FWD > 0, BACK < 0
    };
    float lx_deg = 0, ly_deg = 0, rx_deg = 0, ry_deg = 0;
    // Forward (+Y)
    hands[0].thumb[0] = 0.0f; hands[0].thumb[1] = 1.0f;
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    f832bcb0_tilt(out, 0, lx_deg, ly_deg); f832bcb0_tilt(out, 1, rx_deg, ry_deg);
    CHECK(ly_deg > 30.0f && ry_deg > 30.0f);
    CHECK_NEAR(ly_deg, ry_deg);
    CHECK_NEAR(lx_deg, 0.0); CHECK_NEAR(rx_deg, 0.0);
    // Backward (-Y)
    hands[0].thumb[0] = 0.0f; hands[0].thumb[1] = -1.0f;
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    f832bcb0_tilt(out, 0, lx_deg, ly_deg); f832bcb0_tilt(out, 1, rx_deg, ry_deg);
    CHECK(ly_deg < -30.0f && ry_deg < -30.0f);
    CHECK_NEAR(ly_deg, ry_deg);
    // Right (+X -> negative in f_832bcb0's -stick.x convention)
    hands[0].thumb[0] = 1.0f; hands[0].thumb[1] = 0.0f;
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    f832bcb0_tilt(out, 0, lx_deg, ly_deg); f832bcb0_tilt(out, 1, rx_deg, ry_deg);
    CHECK(lx_deg < -30.0f && rx_deg < -30.0f);
    CHECK_NEAR(lx_deg, rx_deg);
    CHECK_NEAR(ly_deg, 0.0); CHECK_NEAR(ry_deg, 0.0);
    // Left (-X -> positive in f_832bcb0's -stick.x convention)
    hands[0].thumb[0] = -1.0f; hands[0].thumb[1] = 0.0f;
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    f832bcb0_tilt(out, 0, lx_deg, ly_deg); f832bcb0_tilt(out, 1, rx_deg, ry_deg);
    CHECK(lx_deg > 30.0f && rx_deg > 30.0f);
    CHECK_NEAR(lx_deg, rx_deg);
    // Diagonal Forward + Right
    hands[0].thumb[0] = 0.8f; hands[0].thumb[1] = 0.6f;
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(st.walk_x > 0.5f && st.walk_y > 0.4f);
    CHECK(out.direction[0][0][2] > 0.25f);     // tilted right (+X)
    CHECK(out.direction[0][2][2] < -0.20f);    // tilted forward (-Z)
    CHECK_NEAR(out.direction[0][0][2], out.direction[1][0][2]);
    CHECK_NEAR(out.direction[0][2][2], out.direction[1][2][2]);
    CHECK(!st.punch_active[0] && !st.punch_active[1] && !st.guard_active);
    hands[0].thumb[0] = hands[0].thumb[1] = 0.0f;

    // 3. Single right-hand forward punch + wrist roll/yaw twist generates strong unmasked X_game thrust
    //    (> 4g, NOT masked Y_game), populates ang_vel.x (roll) and ang_vel.z (yaw) with exact f_832c66c
    //    curving signs (+ang_vel.x and +ang_vel.z on BOTH hands: < 0 curves RIGHT), & holds >= 6 frames.
    hands[1].velocity_valid = true;
    hands[1].pose.orientation = {0, 0, 0, 1};
    hands[1].linear_velocity = {0.0f, 0.0f, -0.65f};
    // Rolling right wrist clockwise (curve RIGHT) has w_dev.z < 0; yawing right has w_dev.y < 0.
    // f_832c66c uses +ang_vel.x (<0 = right) and +ang_vel.z (<0 = right) for BOTH hands.
    hands[1].angular_velocity = {0.0f, -3.0f, -4.0f};
    mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st);
    CHECK(st.punch_active[1] && st.punch_triggered[1] && !st.punch_from_trigger[1] && !st.punch_active[0] &&
          !st.grab_active);
    CHECK(st.fwd_vel[1] > 0.60f);
    CHECK(out.accel[1][0] > 4.0f);     // unmasked X_game axis read by ARMS f_83bd8c8 (+X_game for Right hand)
    CHECK(out.ang_vel[1][0] < -1.1f);  // right-hand wrist roll clockwise -> strong negative ang_vel.x (curve RIGHT)
    CHECK(out.ang_vel[1][2] < -0.8f);  // wrist yaw right -> strong negative ang_vel.z (curve RIGHT)
    hands[1].linear_velocity = {};
    for (int f = 1; f < 6; ++f) {
        mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st);
        CHECK(st.punch_active[1] && !st.punch_triggered[1] && out.accel[1][0] > 4.0f);
    }
    // Verify left-hand wrist roll clockwise (w_dev.z < 0) produces ang_vel.x < 0 (curve RIGHT) and CCW > 0 (curve LEFT).
    hands[0].pose.orientation = {0, 0, 0, 1};
    hands[0].angular_velocity = {0.0f, 0.0f, -4.0f};
    mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st);
    CHECK(out.ang_vel[0][0] < -0.45f);
    hands[0].angular_velocity = {0.0f, 0.0f, 4.0f};
    mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st);
    CHECK(out.ang_vel[0][0] > 0.45f);
    hands[0].angular_velocity = hands[1].angular_velocity = {};

    // 3b. Angled hook punch (forward + sideways arc) triggers reliably, while pure sideways reposition does not.
    hands[0].velocity_valid = true;
    hands[0].linear_velocity = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 10; ++i) mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    hands[0].linear_velocity = {0.80f, 0.0f, 0.0f};  // pure sideways -> must NOT punch
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(!st.punch_active[0] && !st.punch_triggered[0]);
    hands[0].linear_velocity = {0.50f, 0.0f, -0.35f};  // angled forward hook (horiz = 0.61, fwd = 0.35)
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(st.punch_active[0] && st.punch_triggered[0] && out.accel[0][0] < -4.0f);
    hands[0].linear_velocity = {};
    for (int i = 0; i < 15; ++i) mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(!st.punch_active[0] && !st.punch_active[1]);

    // 4. Simultaneous dual-hand forward punch within grab window triggers Grab with opposite X_game impulses.
    hands[0].velocity_valid = true;
    hands[1].velocity_valid = true;
    hands[0].linear_velocity = {0.0f, 0.0f, -1.2f};
    hands[1].linear_velocity = {0.0f, 0.0f, -1.2f};
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(st.grab_active && st.punch_active[0] && st.punch_active[1]);
    CHECK(out.accel[0][0] < -4.5f && out.accel[1][0] > 4.5f);

    // 4b. Pulling hands backward (retraction) after punch finishes must NEVER false-trigger a punch.
    hands[0].linear_velocity = hands[1].linear_velocity = {0.0f, 0.0f, 0.0f};
    hands[0].angular_velocity = hands[1].angular_velocity = {};
    for (int i = 0; i < 20; ++i) mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(!st.punch_active[0] && !st.punch_active[1] && !st.grab_active);
    hands[1].linear_velocity = {0.0f, 0.0f, 2.5f};  // fast backward pull (+Z)
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    hands[1].linear_velocity = {0.0f, 0.0f, 0.1f};  // abrupt stop -> positive fwd_acc, but fwd_vel <= 0!
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(!st.punch_active[1] && !st.grab_active);
    hands[1].linear_velocity = {};

    // 4c. Trigger (ZL/ZR) fallback punches fire on rising edge in gameplay, and both triggers fire Grab.
    hands[0].trigger = 0.80f;
    mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st, true);
    CHECK(st.punch_triggered[0] && st.punch_from_trigger[0] && st.punch_active[0] && out.accel[0][0] < -4.0f);
    // Pulling right trigger within grab window completes a dual-trigger Grab.
    hands[1].trigger = 0.80f;
    mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st, true);
    CHECK(st.punch_triggered[1] && st.punch_from_trigger[1] && st.grab_active && out.accel[1][0] > 4.5f);
    // Holding triggers down does NOT re-trigger once hold expires; releasing & re-pulling with fallback=false stays silent.
    for (int i = 0; i < 12; ++i) mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st, true);
    CHECK(!st.punch_active[0] && !st.punch_active[1]);
    hands[0].trigger = hands[1].trigger = 0.0f;
    mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st, true);
    hands[0].trigger = 0.90f;
    mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st, false);
    CHECK(!st.punch_active[0] && !st.punch_triggered[0]);
    hands[0].trigger = 0.0f;
    mc.update_hybrid(hands, 1.0f / 60.0f, 0.0f, out, &st, true);

    // 5. Dual grip squeeze AND inward hand-tilt gesture MUST NOT activate Guard (disabled to prevent false triggers).
    hands[0].grip = hands[1].grip = 0.85f;
    hands[0].pose.position = {-0.07f, 0.0f, -0.3f};
    hands[1].pose.position = {0.07f, 0.0f, -0.3f};
    const float s60 = std::sin(0.5236f), c60 = std::cos(0.5236f);  // 60 deg inward roll
    hands[0].pose.orientation = {0.0f, 0.0f, -s60, c60};
    hands[1].pose.orientation = {0.0f, 0.0f, s60, c60};
    for (int i = 0; i < 12; ++i) mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(!st.guard_active);
    hands[0].grip = hands[1].grip = 0.0f;
    hands[0].pose.orientation = hands[1].pose.orientation = {0, 0, 0, 1};

    // 5b. Left Thumbstick Click (L3 / hands[0].btn_thumb) exclusively activates Guard, injects full inward tilt
    //     for f_832bcb0 (L < -40 deg right, R > +40 deg left), and zeroes sticks in desktop_pad_from_controllers
    //     so accidental stick deflection while clicking L3 never overwrites Guard tilt.
    hands[0].btn_thumb = true;
    hands[0].thumb[0] = 0.5f;
    hands[0].thumb[1] = -0.4f;
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(st.guard_active && !st.grab_active);
    f832bcb0_tilt(out, 0, lx_deg, ly_deg);
    f832bcb0_tilt(out, 1, rx_deg, ry_deg);
    CHECK(lx_deg < -45.0f && rx_deg > 45.0f);  // saturates f_832bcb0 40 deg range to exact -1.0 L / +1.0 R
    CHECK_NEAR(ly_deg, 0.0);
    CHECK_NEAR(ry_deg, 0.0);
    const DesktopPadState pg_guard = desktop_pad_from_controllers(hands, ControllerStyle::XboxQuest3, true);
    CHECK(pg_guard.lx == 0 && pg_guard.ly == 0 && pg_guard.rx == 0 && pg_guard.ry == 0);
    CHECK((pg_guard.buttons & hid::kBtnStickL) != 0);
    hands[0].btn_thumb = false;
    hands[0].thumb[0] = hands[0].thumb[1] = 0.0f;
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK(!st.guard_active);

    // 6. Touch face buttons & triggers map cleanly across ControllerStyle modes.
    hands[0].grip = hands[1].grip = 0.0f;
    hands[0].thumb[0] = -1.0f;
    hands[1].trigger = 1.0f;
    hands[1].btn_primary = true;   // Touch A
    hands[1].btn_secondary = false;
    hands[0].btn_primary = true;   // Touch X
    hands[0].btn_menu = true;
    const DesktopPadState px = desktop_pad_from_controllers(hands, ControllerStyle::XboxQuest3);
    CHECK(px.lx == -hid::kStickMax);
    CHECK((px.buttons & (hid::kBtnA | hid::kBtnX | hid::kBtnZR | hid::kBtnPlus)) ==
          (hid::kBtnA | hid::kBtnX | hid::kBtnZR | hid::kBtnPlus));
    const DesktopPadState pn = desktop_pad_from_controllers(hands, ControllerStyle::Nintendo);
    CHECK((pn.buttons & (hid::kBtnB | hid::kBtnY)) == (hid::kBtnB | hid::kBtnY));

    // 6b. FirstPerson6Dof combat button remapping: Touch A -> Jump (kBtnR, no kBtnA); Left Grip AND Right Grip -> Dash (kBtnL).
    //     Cinema2D menu mode stays unchanged (Touch A -> kBtnA, Right Grip -> kBtnR).
    {
        ControllerState fp[2];
        fp[1].btn_primary = true;  // Touch A
        const DesktopPadState fp_jump = desktop_pad_from_controllers(fp, ControllerStyle::XboxQuest3, false, true);
        CHECK((fp_jump.buttons & hid::kBtnR) != 0 && (fp_jump.buttons & hid::kBtnA) == 0);
        const DesktopPadState menu_a = desktop_pad_from_controllers(fp, ControllerStyle::XboxQuest3, false, false);
        CHECK((menu_a.buttons & hid::kBtnA) != 0 && (menu_a.buttons & hid::kBtnR) == 0);

        ControllerState fp_lg[2], fp_rg[2];
        fp_lg[0].grip = 0.9f;  // Left Grip (existing Dash)
        fp_rg[1].grip = 0.9f;  // Right Grip (old Jump -> now also Dash)
        const DesktopPadState d_left = desktop_pad_from_controllers(fp_lg, ControllerStyle::XboxQuest3, false, true);
        const DesktopPadState d_right = desktop_pad_from_controllers(fp_rg, ControllerStyle::XboxQuest3, false, true);
        CHECK((d_left.buttons & hid::kBtnL) != 0 && (d_left.buttons & hid::kBtnR) == 0);
        CHECK((d_right.buttons & hid::kBtnL) != 0 && (d_right.buttons & hid::kBtnR) == 0);
        const DesktopPadState menu_rg = desktop_pad_from_controllers(fp_rg, ControllerStyle::XboxQuest3, false, false);
        CHECK((menu_rg.buttons & hid::kBtnR) != 0 && (menu_rg.buttons & hid::kBtnL) == 0);
    }

    // 7. Untracked hand poses still output valid Thumbs-Up Grip sensors and forward buttons/sticks.
    hands[0].valid = hands[1].valid = false;
    mc.update_hybrid(hands, 1.0f / 90.0f, 0.0f, out, &st);
    CHECK_NEAR(out.accel[0][2], -1.0);
    CHECK_NEAR(out.accel[1][2], -1.0);
    CHECK_NEAR(out.direction[0][1][2], 1.0);
    CHECK_NEAR(out.direction[1][1][2], 1.0);
    const DesktopPadState pu = desktop_pad_from_controllers(hands, ControllerStyle::XboxQuest3);
    CHECK(pu.lx == -hid::kStickMax);
    CHECK((pu.buttons & hid::kBtnA) == hid::kBtnA);
}

static void openxr_manifest_json_parsing() {
#ifdef ARMSVR_WITH_OPENXR
    std::filesystem::path dll;
    std::string name;
    const char* sample =
        "{\n"
        "  \"file_format_version\": \"1.0.0\",\n"
        "  \"runtime\": {\n"
        "    \"name\": \"VirtualDesktopXR\",\n"
        "    \"library_path\": \".\\\\virtualdesktop-openxr.dll\"\n"
        "  }\n"
        "}\n";
    CHECK(xr::parse_openxr_runtime_json(sample, "C:/OpenXR/VD", dll, name));
    CHECK(name == "VirtualDesktopXR");
    CHECK(dll.filename() == "virtualdesktop-openxr.dll");
    CHECK(!xr::parse_openxr_runtime_json("{}", "C:/OpenXR", dll, name));
#endif
}

int main() {
    symmetric_fov_matches_classic_perspective();
    asymmetric_fov_matches_direct_frustum();
    eye_view_composes_game_camera_and_eye();
    motion_at_rest_reads_one_g_up();
    first_person_6dof_anchor_and_stereo_separation();
    hybrid_quest3_controls_motion_and_pad();
    openxr_manifest_json_parsing();
    return test_result("vr_math_test");
}

#include "vr/xr_math.h"

#include <algorithm>
#include <cmath>

namespace armsvr {

Mat33 quat_to_mat33(const Quat& q) {
    const float x = q.x, y = q.y, z = q.z, w = q.w;
    return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
            2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
}

Mat33 transpose(const Mat33& m) { return {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]}; }

Vec3 mul(const Mat33& m, const Vec3& v) {
    return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z,
            m[6] * v.x + m[7] * v.y + m[8] * v.z};
}

Mat34 pose_to_mat34(const Pose& p, float s) {
    Mat33 r = quat_to_mat33(p.orientation);
    return {r[0], r[1], r[2], p.position.x * s, r[3], r[4], r[5], p.position.y * s, r[6], r[7], r[8], p.position.z * s};
}

Mat34 mul(const Mat34& a, const Mat34& b) {
    Mat34 o{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j)
            o[i * 4 + j] = a[i * 4 + 0] * b[0 * 4 + j] + a[i * 4 + 1] * b[1 * 4 + j] + a[i * 4 + 2] * b[2 * 4 + j];
        o[i * 4 + 3] += a[i * 4 + 3];
    }
    return o;
}

Mat34 inverse_rigid(const Mat34& m) {
    Mat34 o{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) o[i * 4 + j] = m[j * 4 + i];
    for (int i = 0; i < 3; ++i) o[i * 4 + 3] = -(o[i * 4 + 0] * m[3] + o[i * 4 + 1] * m[7] + o[i * 4 + 2] * m[11]);
    return o;
}

Mat34 eye_view_matrix(const Mat34& game_view, const Pose& eye_in_local, float world_scale) {
    const Mat34 eye_world = mul(inverse_rigid(game_view), pose_to_mat34(eye_in_local, world_scale));
    return inverse_rigid(eye_world);
}

Pose recenter_pose(Pose p, const Vec3& origin, bool has_origin, float yaw_origin) {
    if (!has_origin) return p;
    const float dx = p.position.x - origin.x;
    const float dy = p.position.y - origin.y;
    const float dz = p.position.z - origin.z;
    if (std::isfinite(yaw_origin) && std::fabs(yaw_origin) > 1e-6f) {
        // Undo initial room yaw with R_y(-yaw_origin) on both position delta and orientation so looking
        // straight ahead in the room aligns dead-center with the fighter->rival anchor while preserving
        // exact stereo IPD vector and full 6DOF head turning/leaning.
        const float c = std::cos(yaw_origin);
        const float s = -std::sin(yaw_origin);  // sin(-yaw_origin)
        p.position.x = c * dx + s * dz;
        p.position.y = dy;
        p.position.z = -s * dx + c * dz;

        const float half = -yaw_origin * 0.5f;
        const float qy = std::sin(half);
        const float qw = std::cos(half);
        const Quat& b = p.orientation;
        p.orientation = {
            qw * b.x + qy * b.z,
            qw * b.y + qy * b.w,
            qw * b.z - qy * b.x,
            qw * b.w - qy * b.y,
        };
    } else {
        p.position = {dx, dy, dz};
    }
    return p;
}

Mat34 first_person_anchor_view(const FirstPersonAnchorInput& in, const FirstPersonConfig& cfg) {
    const float scale = (std::isfinite(cfg.world_scale) && cfg.world_scale > 0.01f) ? cfg.world_scale : 16.0f;
    const Mat34 cam_world = inverse_rigid(in.game_view);
    // Game camera forward in world space is -Z axis (-(3rd column of cam_world)).
    Vec3 fwd{-cam_world[2], 0.0f, -cam_world[10]};
    if (in.has_fighter_anchor) {
        const Vec3 to_target{in.target_pos.x - in.fighter_pos.x, 0.0f, in.target_pos.z - in.fighter_pos.z};
        const float len2 = to_target.x * to_target.x + to_target.z * to_target.z;
        if (std::isfinite(len2) && len2 > 1e-4f) fwd = to_target;
    }
    const float flen = std::sqrt(fwd.x * fwd.x + fwd.z * fwd.z);
    if (flen > 1e-5f) {
        fwd.x /= flen;
        fwd.z /= flen;
    } else {
        fwd = {0.0f, 0.0f, -1.0f};
    }

    // OpenXR LOCAL coordinates: +X right, +Y up, -Z forward.
    const Vec3 up{0.0f, 1.0f, 0.0f};
    const Vec3 back{-fwd.x, 0.0f, -fwd.z};
    // right = up x back = (-fwd.z, 0, fwd.x)
    const Vec3 right{up.y * back.z - up.z * back.y, 0.0f, up.x * back.y - up.y * back.x};

    Vec3 anchor_pos{};
    if (in.has_fighter_anchor) {
        anchor_pos = {
            in.fighter_pos.x + fwd.x * (cfg.head_forward_offset_m * scale),
            in.fighter_pos.y + cfg.eye_height_m * scale,
            in.fighter_pos.z + fwd.z * (cfg.head_forward_offset_m * scale),
        };
    } else {
        anchor_pos = {
            cam_world[3] + fwd.x * (cfg.fallback_forward_m * scale),
            cam_world[7],
            cam_world[11] + fwd.z * (cfg.fallback_forward_m * scale),
        };
    }

    const Mat34 anchor_world = {
        right.x, up.x, back.x, anchor_pos.x,
        right.y, up.y, back.y, anchor_pos.y,
        right.z, up.z, back.z, anchor_pos.z,
    };
    return inverse_rigid(anchor_world);
}

float first_person_near_plane(float game_near, float game_far, const FirstPersonConfig& cfg) {
    const float scale = (std::isfinite(cfg.world_scale) && cfg.world_scale > 0.01f) ? cfg.world_scale : 16.0f;
    const float min_near = std::max(0.1f, cfg.head_clip_near_m * scale);
    const float safe_base = (std::isfinite(game_near) && game_near > 0.01f) ? game_near : 1.0f;
    const float max_near = (std::isfinite(game_far) && game_far > 2.0f) ? (game_far * 0.25f) : 100.0f;
    return std::min(std::max(safe_base, min_near), max_near);
}

FovTan union_fov_tan(const FovTan& l, const FovTan& r) {
    return {std::min(l.left, r.left), std::max(l.right, r.right), std::max(l.up, r.up), std::min(l.down, r.down)};
}

float pose_yaw_radians(const Quat& q) {
    const Mat33 r = quat_to_mat33(q);
    // Forward vector is -col2 = (-r[2], -r[5], -r[8]); yaw 0 looks along -Z, +90deg turns toward -X.
    return std::atan2(r[2], r[8]);
}

Pose cinema_quad_pose_from_head(const Pose& head_pose, float distance_m, float y_offset_m) {
    const float dist = (std::isfinite(distance_m) && distance_m > 0.3f) ? distance_m : 2.50f;
    const float y_off = std::isfinite(y_offset_m) ? y_offset_m : 0.15f;
    const bool finite_pos =
        std::isfinite(head_pose.position.x) && std::isfinite(head_pose.position.y) && std::isfinite(head_pose.position.z);
    const bool finite_ori =
        std::isfinite(head_pose.orientation.x) && std::isfinite(head_pose.orientation.y) &&
        std::isfinite(head_pose.orientation.z) && std::isfinite(head_pose.orientation.w);
    if (!finite_pos || !finite_ori) {
        return {{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, y_off, -dist}};
    }
    const float yaw = pose_yaw_radians(head_pose.orientation);
    const float fwd_x = -std::sin(yaw);
    const float fwd_z = -std::cos(yaw);
    const float half = yaw * 0.5f;
    Pose q{};
    q.orientation = {0.0f, std::sin(half), 0.0f, std::cos(half)};
    q.position = {
        head_pose.position.x + fwd_x * dist,
        head_pose.position.y + y_off,
        head_pose.position.z + fwd_z * dist,
    };
    return q;
}

FovTan fov_tan_from_angles(float l, float r, float u, float d) {
    return {std::tan(l), std::tan(r), std::tan(u), std::tan(d)};
}

PerspectiveParams perspective_from_fov(const FovTan& f, float near_z, float far_z) {
    // At distance 1 the frustum spans [left, right] x [down, up]. The game builds height h = 2*tan(fovy/2),
    // width w = h*aspect, and shifts the centre by (off_x*w, off_y*h).
    const float h = f.up - f.down, w = f.right - f.left;
    return {near_z, far_z, 2.0f * std::atan(h * 0.5f), w / h, (f.right + f.left) / (2.0f * w), (f.up + f.down) / (2.0f * h)};
}

Mat44 perspective_matrix(const PerspectiveParams& p) {
    const float n = p.near_z, f = p.far_z;
    const float h = 2.0f * n * std::tan(p.fovy * 0.5f), w = h * p.aspect;
    const float l = w * p.off_x - w * 0.5f, r = w * p.off_x + w * 0.5f;
    const float b = h * p.off_y - h * 0.5f, t = h * p.off_y + h * 0.5f;
    Mat44 m{};
    m[0] = 2 * n / (r - l);
    m[2] = (r + l) / (r - l);
    m[5] = 2 * n / (t - b);
    m[6] = (t + b) / (t - b);
    m[10] = -(f + n) / (f - n);
    m[11] = -2 * f * n / (f - n);
    m[14] = -1;
    return m;
}

}  // namespace armsvr

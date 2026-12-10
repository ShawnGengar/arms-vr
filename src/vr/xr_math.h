#pragma once
// Conversions between OpenXR poses/FOVs and the game's camera data (docs/engine_map.md §2.3-2.4).
// Conventions, shared by OpenXR and the game's LookAtCamera: right-handed, +Y up, camera looks down -Z.
#include <array>

namespace armsvr {

struct Vec3 { float x = 0, y = 0, z = 0; };
struct Quat { float x = 0, y = 0, z = 0, w = 1; };  // XrQuaternionf order
struct Pose { Quat orientation; Vec3 position; };   // XrPosef

using Mat33 = std::array<float, 9>;   // row-major
using Mat34 = std::array<float, 12>;  // row-major [R | t]: LookAtCamera+0x08, CameraSnapshot+0x00/+0x30
using Mat44 = std::array<float, 16>;  // row-major: PerspectiveProjection_makeMatrix output, CameraSnapshot+0x90

// Tangents of the four half-angles of an XrFovf (left and down are negative).
struct FovTan { float left, right, up, down; };

// PerspectiveProjection fields +0x98..+0xB8 (fovy in radians).
struct PerspectiveParams { float near_z, far_z, fovy, aspect, off_x, off_y; };

// First-person 6DOF attachment & own-head clipping configuration.
struct FirstPersonConfig {
    float world_scale = 12.5f;           // ARMS game units per metre (configurable in arms_vr.ini via vr_world_scale)
    float eye_height_m = 1.43f;          // real fighter eye height above All_Root (~17.88 game units at scale=12.5; vr_fp_height)
    float head_forward_offset_m = 0.33f; // shift forward past skull while giving gloves/arena breathing room (vr_fp_forward)
    float head_clip_near_m = 0.20f;      // minimum near-clip distance in metres to clip own skull while keeping arms visible
    float fallback_forward_m = 2.0f;     // forward shift from 3rd-person camera when fighter anchor is unavailable
};

struct FirstPersonAnchorInput {
    Mat34 game_view{};                   // world -> game camera
    Vec3 fighter_pos{};                  // fighter world position (PlayerCamera+0x4E0)
    Vec3 target_pos{};                   // rival/look target world position (PlayerCamera+0x5FC)
    bool has_fighter_anchor = false;
};

Mat33 quat_to_mat33(const Quat& q);
Mat33 transpose(const Mat33& m);
Vec3 mul(const Mat33& m, const Vec3& v);
Mat34 pose_to_mat34(const Pose& p, float translation_scale = 1.0f);  // local -> parent
Mat34 mul(const Mat34& a, const Mat34& b);                           // a * b (affine)
Mat34 inverse_rigid(const Mat34& m);                                 // R^T, -R^T t

// View matrix of one eye: the game camera/anchor becomes the origin of the XR LOCAL space.
Mat34 eye_view_matrix(const Mat34& game_view, const Pose& eye_in_local, float world_scale);
// Subtracts the full 3D seated head origin (X, Y, Z) and optional room yaw origin so eye height and
// forward look direction anchor dead-center while preserving full 6DOF motion & exact stereo IPD.
Pose recenter_pose(Pose p, const Vec3& origin, bool has_origin, float yaw_origin = 0.0f);

// Computes a horizon-level world->anchor view attached to the player fighter's head/shoulders
// with a slight forward offset so the inside of the fighter's head mesh is clipped while arms/gloves remain visible.
Mat34 first_person_anchor_view(const FirstPersonAnchorInput& in, const FirstPersonConfig& cfg);
float first_person_near_plane(float game_near, float game_far, const FirstPersonConfig& cfg);
FovTan union_fov_tan(const FovTan& left, const FovTan& right);
float pose_yaw_radians(const Quat& q);
// Places an upright Cinema2D quad directly in front of the player's current eye height (+y_offset_m) and yaw.
Pose cinema_quad_pose_from_head(const Pose& head_pose, float distance_m = 2.50f, float y_offset_m = 0.15f);

FovTan fov_tan_from_angles(float angle_left, float angle_right, float angle_up, float angle_down);
// Asymmetric eye frustum expressed with the game's own parameters (fovy/aspect + lens offsets).
PerspectiveParams perspective_from_fov(const FovTan& fov, float near_z, float far_z);
// Same formula as PerspectiveProjection_makeMatrix (Ghidra 00a5ed68): OpenGL-style, z in [-1, 1].
Mat44 perspective_matrix(const PerspectiveParams& p);

}  // namespace armsvr

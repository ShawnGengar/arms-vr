#pragma once
// Overrides of game functions that feed VR data into the native code paths.
#include <atomic>
#include <condition_variable>
#include <mutex>

#include "runtime/dispatch.h"
#include "runtime/loader.h"
#include "vr/xr_runtime.h"

namespace armsvr {

// Ghidra addresses (project ARMS_1214, image base 0x100000) from docs/engine_map.md.
// Convert with from_ghidra() before use.
namespace game {
inline constexpr GuestAddr CameraController_calc = 0x001062b8;                // virtual (CameraController*) -> calls CameraController_update
inline constexpr GuestAddr CameraController_update = 0x001080c0;              // (CameraController*) [direct-called from CameraController_calc]
inline constexpr GuestAddr CameraSnapshot_setViewAndProjection = 0x00acdde4;  // (snapshot, view34*, Projection*)
inline constexpr GuestAddr Layer_draw = 0x00afa130;                           // virtual agl::lyr::Layer::preDrawImpl -> guest 0x89fa130
inline constexpr GuestAddr Layer_postDraw = 0x00afa74c;                       // virtual agl::lyr::Layer::postDrawImpl -> guest 0x89fa74c
inline constexpr GuestAddr GfxLayer_drawStep = 0x00afaaa4;                    // virtual (GfxLayer*, drawStepInfo*) -> guest 0x89faaa4
inline constexpr GuestAddr ViewCameraMgr_setView = 0x00b1300c;                // (ViewEntry*, slot, prevView34*, proj*, curView34*) -> guest 0x8a1300c
inline constexpr GuestAddr ViewCameraMgr_updateUbo = 0x00b13544;              // (ViewEntry*, flag) -> uploads CameraSnapshot to GPU UBO (guest 0x8a13544)
inline constexpr GuestAddr UiTransitionPage_calc = 0x007c2e68;                // virtual vtable[0xa8] of 0x952ac08 (guest 0x86c2e68)
inline constexpr GuestAddr UiPage_tryLateInit = 0x007ab284;                   // (UiPage*) -> guest 0x86ab284
inline constexpr GuestAddr SceneRenderer_draw = 0x0021b198;                   // virtual (SceneDraw*, drawCtx, pass, ..., viewParams*) -> calls SceneRenderer_setViewMatrices
inline constexpr GuestAddr SceneRenderer_setViewMatrices = 0x00a7af3c;        // (s0 near, s1 far, renderer, idx, proj16*, camWorld34*)
inline constexpr GuestAddr PlayerInput_updateControlType = 0x003f1de8;        // virtual (PlayerInput*) -> manages MotionCalib & controlType
inline constexpr GuestAddr InputSource_update = 0x00c455ac;                   // virtual (InputSource*)
inline constexpr GuestAddr InputSource_injectPadAndMotion = 0x00c45fb4;       // (InputSource*, PadState*, MotionSample*)
inline constexpr GuestAddr InputSource_getByIndex = 0x00cb6874;               // (uint idx) -> InputSource*
inline constexpr GuestAddr InputMgr_update = 0x00a36eec;                      // (InputMgr*): alternative raw-hid injection point
inline constexpr GuestAddr PerspectiveProjection_vtable = 0x01610c98;
inline constexpr GuestAddr PlayerCamera_vtable = 0x0150aab0;                  // guest 0x940aab0
inline constexpr GuestAddr PlayerCameraVolley_vtable = 0x015cf740;            // guest 0x94cf740
inline constexpr GuestAddr PlayerCameraMatoate_vtable = 0x015cd6e8;           // guest 0x94cd6e8
}  // namespace game

enum class CameraHook {
    Snapshot,       // CameraSnapshot_setViewAndProjection: eye view + eye frustum via the game's own Projection
    SceneRenderer,  // SceneRenderer_setViewMatrices: replace the final matrices just before rendering
};

enum class VrViewMode : std::uint8_t {
    Cinema2D = 0,         // Menus, Fighter Select, VS, Intro, Replay: stable 2D cinema screen
    FirstPerson6Dof = 1,  // Active match: 6DOF first-person attached to player's head/shoulders
};

enum class StereoPhase : std::uint8_t {
    Inactive = 0,
    Eye0Pending = 1,
    Eye0Presented = 2,
    Eye1Pending = 3,
    Eye1Presented = 4,
};

struct VrBridge {
    XrRuntime* xr = nullptr;       // active XR runtime (non-owning)
    XrFrame frame;                 // filled once per frame by the XrRuntime
    int eye = 0;                   // eye being rendered (0 = left, 1 = right)
    float world_scale = 12.5f;     // game units per metre (configurable in arms_vr.ini via vr_world_scale)
    CameraHook camera_hook = CameraHook::SceneRenderer;
    std::atomic<VrViewMode> view_mode{VrViewMode::Cinema2D};
    FirstPersonConfig fp_config{};
    FirstPersonAnchorInput fp_input{};
    Mat34 fp_anchor_view{};
    bool has_fp_anchor = false;
    bool stereo_pass_active = false;              // main-thread-only: active across hook_proc_draw Eye 0/1 passes
    std::atomic<bool> stereo_rerecording{false};  // armed ONLY in hook_gfx_mgr_draw during main-thread stereo re-record
    std::atomic<GuestAddr> stereo_active_display0{0};  // Display0 pointer while skipping redundant procCalc worker recording
    bool stereo_workers_drained = false;
    std::uint64_t proc_calc_seq = 0;
    std::uint64_t last_drained_proc_calc_seq = ~std::uint64_t{0};
    std::int64_t last_stereo_frame_ns = 0;
    GuestAddr active_snapshot_addr = 0;
    GuestAddr active_render_cam = 0;
    GuestAddr active_lookat_addr = 0;
    GuestAddr active_proj_addr = 0;
    float fp_orig_near = 1.0f;
    float fp_orig_far = 20000.0f;
    bool has_proj_template = false;
    std::uint32_t frames_since_cam_calc = 0;
    Vec3 seated_origin{};          // full 3D seated head origin (X, Y, Z) in OpenXR LOCAL space
    float seated_yaw = 0.0f;       // initial head yaw in OpenXR LOCAL space (undone on recenter so forward is dead-center)
    bool has_seated_origin = false;
    // Per-frame Eye 0 -> Eye 1 camera state captured during stereo re-recording so Eye 1 never replays Eye 0's
    // stale camera UBO. Cleared at every frame boundary and scene/mode transition.
    std::mutex stereo_state_mu;
    GuestAddr stereo_view_entry = 0;
    GuestAddr stereo_view_cam_data = 0;
    std::uint8_t stereo_view_flags = 0;
    std::array<std::uint8_t, 0x370> stereo_saved_vcd{};
    bool stereo_has_saved_vcd = false;
    int stereo_last_vcd_eye = -1;
    // Cached per-eye view/projection computed once per eye in hook_gfx_mgr_draw so hook_gfx_layer_draw
    // avoids redundant trig/ViewCameraMgr_setView work across all ~15-20 render steps of the same eye.
    int stereo_cached_cam_eye = -1;
    Mat34 stereo_cached_eye_view{};
    PerspectiveParams stereo_cached_eye_pp{};
    int stereo_applied_vcd_eye = -1;
    GuestAddr stereo_applied_view_entry = 0;
    MotionSample cached_motion{};
    bool has_cached_motion = false;
    std::mutex frame_mu;

    // Synchronizes dual-eye stereo rendering (main thread) with OpenXR submission (Presentation Thread).
    std::mutex stereo_mu;
    std::condition_variable stereo_cv;
    StereoPhase stereo_phase = StereoPhase::Inactive;
    std::uint64_t proc_draw_seq = 0;
    std::uint64_t present_done_seq = 0;
    bool stereo_eye0_done = false;
    bool stereo_eye1_done = false;
    bool stereo_aborted = false;
    XrFrame stereo_rendered_frame{};  // main-thread copy used across Eye 0 & Eye 1 rendering
    XrFrame stereo_submit_frame{};    // Presentation-Thread copy locked under stereo_mu for xrEndFrame

    std::uint32_t player_index = 0;  // InputSource index that receives the VR controllers
    MotionConverter motion{MotionMode::HybridQuest3};
    // Set by install_vr_hooks.
    Dispatcher* dispatcher = nullptr;
    GuestAddr scratch = 0;         // guest buffer for matrices/pad/motion passed to game code
    GuestAddr player_source = 0;   // cached InputSource_getByIndex(player_index)

    // Thread-safe publication of freshly polled OpenXR frame (called from Presentation Thread).
    void publish_vr_frame(const XrFrame& polled, bool session_active);
    XrFrame snapshot_vr_frame();

    // Dual-eye stereo handshake between main thread (procDraw_) and Presentation Thread (present).
    void note_proc_draw_begin();
    void note_proc_draw_skipped();
    bool wait_prior_presents_drained(int timeout_ms);
    void begin_stereo_eye0(const XrFrame& rendered_frame);
    bool wait_stereo_eye0_done(int timeout_ms);
    void begin_stereo_eye1();
    bool wait_stereo_eye1_done(int timeout_ms);
    StereoPhase current_stereo_phase();
    XrFrame stereo_frame_for_submit();
    void mark_stereo_eye0_presented();
    void mark_stereo_eye1_presented();
    void signal_stereo_present_done();
    void complete_stereo_eye0();
    void complete_stereo_eye1();
    void abort_stereo_wait();
};

// Commits the scratch buffer and registers the overrides. One bridge per process.
void install_vr_hooks(Dispatcher& d, VrBridge& bridge);

// Writes an eye frustum into a guest PerspectiveProjection and marks its cached matrices dirty.
void write_perspective(GuestMemory& m, GuestAddr projection, const PerspectiveParams& p);

}  // namespace armsvr

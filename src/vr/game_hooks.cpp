#include "vr/game_hooks.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "gfx/nvn/nvn_shim.h"
#include "gfx/vk/hud_pacer.h"
#include "runtime/host_settings.h"

namespace armsvr {
namespace {

VrBridge* g_bridge = nullptr;
vk::SimStepGate g_sim_gate{};
// Virtual vtable entry points in Lp::Sys::GameFramework (invoked via rt::call / Dispatcher).
constexpr GuestAddr kLpGameFrameworkProcFrame = 0x8bc3b64ull;
constexpr GuestAddr kLpGameFrameworkProcCalc = 0x8bc3bf4ull;
constexpr GuestAddr kLpGameFrameworkProcDraw = 0x8bc3bf8ull;
constexpr GuestAddr kLpGameFrameworkProcPresentDone = 0x8bc3c38ull;
// GOT entries and native agl::lyr / Sys::GfxMgr DisplayList pipeline addresses (mDrawMode == 1).
constexpr GuestAddr kRenderCamMgrGot = 0x956c3c0ull;        // *(*0x956c3c0) = agl::lyr::Renderer*
constexpr GuestAddr kPauseMgrGot = 0x956d158ull;            // *(*0x956d158) = Lp::Sys::PauseMgr* (+0x334/+0x338 bit 3 = PollPausePage)
constexpr GuestAddr kAppSystemGot = 0x956fa78ull;           // *(*0x956fa78) = App::System* (+0x228 = dynamic res mgr, f_80cf724)
constexpr GuestAddr kGfxMgrDraw = 0x8a6e270ull;             // virtual Sys::GfxMgr::draw (GfxMgr*)
constexpr GuestAddr kGfxMgrFinishCalcDraw = 0x8a6f794ull;   // (GfxMgr*): drains procCalc_ worker threads
constexpr GuestAddr kDisplayListMgrReset = 0x89f4b88ull;    // (DisplayListMgr*, advanceRing): resets DL offsets/slots
constexpr GuestAddr kDisplayRecordDrawJobs = 0x89f4164ull;  // (Display*, jobList=0): runs +0xc0/+0xc8/pre/post sync
constexpr GuestAddr kDisplayRecordPostJobs = 0x89f424cull;  // (Display*, jobList=0): runs +0xd0 jobs sync
constexpr GuestAddr kDisplaySortLists = 0x89f423cull;       // (Display*): sorts Display+0xfc8 DisplayLists
constexpr GuestAddr kDisplayListJobInvoke = 0x89e5d1cull;   // virtual job->vtable[+0x10]: executes a DisplayList job
constexpr GuestAddr kGfxLayer3DCustomStep = 0x80d2068ull;   // delegate step 12/13/14 of Layer_3D (vt=0x9426f40); step 13 draws eui 3D-layer UI (enemy health bar)
// XLink2 (ELink2 / SLink2) addresses for end-of-match parallel calc / teardown synchronization.
constexpr GuestAddr kXlinkUserInstanceELinkCalc = 0x8acd678ull;  // virtual vtable 0x95210c0 +0x20 (0 direct callers)
constexpr GuestAddr kXlinkUserInstanceSLinkCalc = 0x8acfd7cull;  // virtual vtable 0x95212c0 +0x20 (0 direct callers)
constexpr GuestAddr kXlinkUserGetSystem = 0x8ad9028ull;          // User::getSystem (User*) -> System*
constexpr GuestAddr kXlinkEventReEmit = 0x8ad2a44ull;            // Event::reEmit_ (Event*, ResAssetCallTable*)
constexpr std::size_t kCameraSnapshotBytes = 0x240;
constexpr std::size_t kViewCameraDataBytes = 0x370;
constexpr std::size_t kLookAtCameraBytes = 0x60;
constexpr std::size_t kPerspectiveProjBytes = 0xC0;

constexpr GuestAddr kScratch = 0xE'0000'0000;  // 56 GiB: bridge-owned, inside the GuestMemory reserve
constexpr GuestAddr kScratchSize = 0x1000;
// Scratch layout (offsets from kScratch).
constexpr GuestAddr kViewEye = 0x000;          // Mat34 (0x30 bytes)
constexpr GuestAddr kPad = 0x300;              // PadState (0xA0 bytes)
constexpr GuestAddr kMotion = 0x400;           // MotionSample (0xA8 bytes)
constexpr GuestAddr kProjObj = 0x500;          // PerspectiveProjection clone (0x100 bytes)
constexpr GuestAddr kFakeViewCamMgr = 0x600;   // synthetic ViewEntry header (+0x10 count=1, +0x18 ptr)

float env_float(const char* name, float fallback) {
    if (const char* e = std::getenv(name); e && e[0]) {
        char* end = nullptr;
        const float v = std::strtof(e, &end);
        if (end != e && std::isfinite(v) && v > 0.01f) return v;
    }
    return fallback;
}

bool env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] && e[0] != '0';
}

int env_int(const char* name, int fallback = 0) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return fallback;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return (end != e) ? static_cast<int>(v) : fallback;
}

FirstPersonConfig load_fp_config() {
    FirstPersonConfig cfg{};
    cfg.world_scale = env_float("ARMSVR_WORLD_SCALE", host_vr_world_scale());
    cfg.eye_height_m = env_float("ARMSVR_FP_HEIGHT", host_vr_fp_height());
    cfg.head_forward_offset_m = env_float("ARMSVR_FP_FORWARD", host_vr_fp_forward());
    return cfg;
}

bool is_player_gameplay_camera_vtable(GuestAddr vt) {
    return vt == from_ghidra(game::PlayerCamera_vtable) ||
           vt == from_ghidra(game::PlayerCameraVolley_vtable) ||
           vt == from_ghidra(game::PlayerCameraMatoate_vtable);
}

bool is_finite_vec3(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// GuestMemory::contains() only checks against the 64 GiB address-space ceiling, NOT whether a page is
// committed. Guard every dereferenced guest object/vtable pointer against null, low integers, unaligned
// garbage, and out-of-range values before reading.
bool is_valid_guest_obj_ptr(const GuestMemory& m, GuestAddr p, std::uint64_t n) {
    if (p < 0x8000000ull || p >= kScratch || (p & 7ull) != 0) return false;
    return m.contains(p, n);
}

bool is_valid_vtable_ptr(const GuestMemory& m, GuestAddr vt) {
    // All ARMS main.elf vtables live in rodata (0x8000000..0x9769000), 8-byte aligned.
    if (vt < 0x8000000ull || vt >= 0x9800000ull || (vt & 7ull) != 0) return false;
    return m.contains(vt, 8);
}

bool is_valid_guest_code_ptr(GuestAddr p) {
    return p >= 0x8000000ull && p < 0x9769000ull && (p & 3ull) == 0;
}

bool is_gfx_layer_vtable(GuestMemory& m, GuestAddr layer) {
    if (!is_valid_guest_obj_ptr(m, layer, 8)) return false;
    const GuestAddr vt = m.read<GuestAddr>(layer);
    if (!is_valid_vtable_ptr(m, vt)) return false;
    // Verified from ARMS rodata RELA: 3D GfxLayer vtables are 0x95168c0 and 0x9426f40, both with
    // slot +0x78 == 0x89fae34; 2D UI layers (0x9426e30, 0x95167e0, 0x9533a20) have +0x78 == 0x80d38b0.
    return vt == 0x95168c0ull || vt == 0x9426f40ull ||
           (m.contains(vt + 0x78, 8) && m.read<GuestAddr>(vt + 0x78) == 0x89fae34ull);
}

void sanitize_near_far(float& near_z, float& far_z) {
    if (!std::isfinite(near_z) || near_z <= 1e-4f || near_z > 1000.0f) near_z = 1.0f;
    if (!std::isfinite(far_z) || far_z <= near_z + 1.0f || far_z > 1e7f) far_z = 20000.0f;
}

void write_lookat_camera(GuestMemory& m, GuestAddr lookat, const Mat34& eye_view) {
    if (!lookat || !m.contains(lookat, kLookAtCameraBytes)) return;
    const Mat34 cam_world = inverse_rigid(eye_view);
    const Vec3 pos{cam_world[3], cam_world[7], cam_world[11]};
    const Vec3 fwd{-cam_world[2], -cam_world[6], -cam_world[10]};
    const Vec3 up{cam_world[1], cam_world[5], cam_world[9]};
    // Matches f_813e998 (shard_008.cpp:17159): at = pos + fwd * 30.0f
    const Vec3 at{pos.x + fwd.x * 30.0f, pos.y + fwd.y * 30.0f, pos.z + fwd.z * 30.0f};
    m.write(lookat + 0x08, eye_view);
    m.write(lookat + 0x38, pos);
    m.write(lookat + 0x44, at);
    m.write(lookat + 0x50, up);
}

void resolve_render_camera_targets(VrBridge& b, GuestMemory& m, GuestAddr ctrl, std::uint32_t cam_idx) {
    GuestAddr render_cam = 0;
    GuestAddr lookat = (ctrl && m.contains(ctrl + 0x438, 8)) ? m.read<GuestAddr>(ctrl + 0x438) : 0;
    GuestAddr proj = (ctrl && m.contains(ctrl + 0x440, 8)) ? m.read<GuestAddr>(ctrl + 0x440) : 0;

    if (m.contains(kRenderCamMgrGot, 8)) {
        const GuestAddr mgr_ptr_addr = m.read<GuestAddr>(kRenderCamMgrGot);
        if (mgr_ptr_addr && m.contains(mgr_ptr_addr, 8)) {
            const GuestAddr mgr = m.read<GuestAddr>(mgr_ptr_addr);
            if (mgr && m.contains(mgr + 0x40, 0x10)) {
                const std::uint32_t count = m.read<std::uint32_t>(mgr + 0x40);
                const GuestAddr arr = m.read<GuestAddr>(mgr + 0x48);
                if (arr && count > 0) {
                    const std::uint32_t raw_idx = cam_idx * 2u + 10u;
                    const std::uint32_t idx = (raw_idx < count) ? raw_idx : 0u;
                    if (m.contains(arr + idx * 8ull, 8)) {
                        render_cam = m.read<GuestAddr>(arr + idx * 8ull);
                        if (render_cam && m.contains(render_cam + 0x70, 0x10)) {
                            const GuestAddr rc_lookat = m.read<GuestAddr>(render_cam + 0x70);
                            const GuestAddr rc_proj = m.read<GuestAddr>(render_cam + 0x78);
                            if (rc_lookat) lookat = rc_lookat;
                            if (rc_proj) proj = rc_proj;
                        }
                    }
                }
            }
        }
    }

    b.active_render_cam = render_cam;
    b.active_lookat_addr = (lookat && m.contains(lookat, kLookAtCameraBytes)) ? lookat : 0;
    b.active_proj_addr =
        (proj && m.contains(proj, 0x100) && m.read<GuestAddr>(proj) == from_ghidra(game::PerspectiveProjection_vtable))
            ? proj
            : 0;

    if (!b.has_proj_template && b.active_proj_addr) {
        std::memcpy(m.host(b.scratch + kProjObj), m.host(b.active_proj_addr), 0x100);
        b.has_proj_template = true;
    }
}

void compute_eye_camera(VrBridge& b, const Pose& eye_pose_local, const FovTan& eye_fov, float orig_near,
                        float orig_far, Mat34& out_view, PerspectiveParams& out_pp) {
    sanitize_near_far(orig_near, orig_far);
    Vec3 origin{};
    float yaw_origin = 0.0f;
    bool has_origin = false;
    {
        std::lock_guard<std::mutex> lk(b.frame_mu);
        origin = b.seated_origin;
        yaw_origin = b.seated_yaw;
        has_origin = b.has_seated_origin;
    }
    const Pose centered = recenter_pose(eye_pose_local, origin, has_origin, yaw_origin);
    out_view = eye_view_matrix(b.fp_anchor_view, centered, b.fp_config.world_scale);
    const float near_fp = first_person_near_plane(orig_near, orig_far, b.fp_config);
    out_pp = perspective_from_fov(eye_fov, near_fp, orig_far);
}

void clear_stereo_frame_state(VrBridge& b) {
    std::lock_guard<std::mutex> lk(b.stereo_state_mu);
    b.stereo_view_entry = 0;
    b.stereo_view_cam_data = 0;
    b.stereo_view_flags = 0;
    b.stereo_has_saved_vcd = false;
    b.stereo_last_vcd_eye = -1;
    b.stereo_cached_cam_eye = -1;
    b.stereo_applied_vcd_eye = -1;
    b.stereo_applied_view_entry = 0;
}

void clear_fp_camera_targets(VrBridge& b) {
    b.view_mode = VrViewMode::Cinema2D;
    b.has_fp_anchor = false;
    b.fp_input.has_fighter_anchor = false;
    b.active_snapshot_addr = 0;
    b.active_render_cam = 0;
    b.active_lookat_addr = 0;
    b.active_proj_addr = 0;
    // Leave stereo_active_display0 intact for hook_gfx_mgr_draw's exchange(0) transition handler so the
    // very first Cinema2D frame after leaving FirstPerson6Dof re-records Display0 if workers skipped it.
    b.last_stereo_frame_ns = 0;
    clear_stereo_frame_state(b);
}

// Queries ARMS's native Lp::Sys::PauseMgr singleton (*(*0x956d158)). Verified from PollPausePage
// (f_8672490 / f_8672534) and PauseMgr::calc (f_8b44d48): bit 3 (0x08) in mActivePauseFlags (+0x334)
// and mRawPauseFlags (+0x338) is set on the exact frame the in-match Pause/Menu opens and cleared on resume.
bool is_game_pause_menu_active(GuestMemory& m) {
    if (!m.contains(kPauseMgrGot, 8)) return false;
    const GuestAddr slot = m.read<GuestAddr>(kPauseMgrGot);
    if (!is_valid_guest_obj_ptr(m, slot, 8)) return false;
    const GuestAddr pm = m.read<GuestAddr>(slot);
    if (!is_valid_guest_obj_ptr(m, pm, 0x350)) return false;
    const std::uint32_t active_flags = m.read<std::uint32_t>(pm + 0x334ull);
    const std::uint32_t raw_flags = m.read<std::uint32_t>(pm + 0x338ull);
    return ((active_flags | raw_flags) & 0x08u) != 0u;
}

bool match_active_3d_gfx_layer(const VrBridge& b, GuestMemory& m, GuestAddr layer, GuestAddr* out_scene_draw = nullptr,
                               GuestAddr* out_view_entry = nullptr, GuestAddr* out_view_cam_data = nullptr,
                               bool* out_rc_match = nullptr) {
    // MUST check is_gfx_layer_vtable FIRST before touching GfxLayer-only offsets (+0x1030, +0x1098);
    // 2D UI layers (e.g. vtable 0x9426e30) are smaller and hold unrelated integer data at +0x1030.
    if (!is_valid_guest_obj_ptr(m, layer, 0x10a0) || !is_gfx_layer_vtable(m, layer)) return false;
    const GuestAddr scene_draw = m.read<GuestAddr>(layer + 0x1030);
    const std::int8_t view_idx = m.read<std::int8_t>(layer + 0x1098);
    if (view_idx != 0 || !is_valid_guest_obj_ptr(m, scene_draw, 0x110)) return false;

    const std::uint32_t view_count = m.read<std::uint32_t>(scene_draw + 0xf8);
    const GuestAddr views_arr = m.read<GuestAddr>(scene_draw + 0x100);
    if (view_count == 0 || view_count > 64u || !is_valid_guest_obj_ptr(m, views_arr, 0x3e8)) return false;

    const GuestAddr view_entry = views_arr;
    const std::uint32_t cam_count = m.read<std::uint32_t>(view_entry + 0x10);
    const GuestAddr view_cam_data = m.read<GuestAddr>(view_entry + 0x18);
    const GuestAddr view_rc = m.read<GuestAddr>(view_entry + 0x398);
    // ARMS ViewEntry allocates >= 23 camera slots (e.g. slot 0x16 in shard_007.cpp:56673); allow up to 128.
    if (cam_count == 0 || cam_count > 128u || !is_valid_guest_obj_ptr(m, view_cam_data, kViewCameraDataBytes))
        return false;

    bool rc_match = (b.active_render_cam != 0 && view_rc == b.active_render_cam);
    if (!rc_match && is_valid_guest_obj_ptr(m, view_rc, 0x80)) {
        const GuestAddr v_lookat = m.read<GuestAddr>(view_rc + 0x70);
        const GuestAddr v_proj = m.read<GuestAddr>(view_rc + 0x78);
        rc_match = (b.active_lookat_addr != 0 && v_lookat == b.active_lookat_addr) ||
                   (b.active_proj_addr != 0 && v_proj == b.active_proj_addr);
    }
    const bool is_persp = (m.read<std::uint8_t>(view_cam_data + 0x264) != 0);
    if (!rc_match && !(b.active_render_cam == 0 && is_persp)) return false;

    if (out_scene_draw) *out_scene_draw = scene_draw;
    if (out_view_entry) *out_view_entry = view_entry;
    if (out_view_cam_data) *out_view_cam_data = view_cam_data;
    if (out_rc_match) *out_rc_match = rc_match;
    return true;
}

bool force_dirty_view_entry_ubo(GuestMemory& m, GuestAddr view_entry) {
    if (!is_valid_guest_obj_ptr(m, view_entry, 0x3e8)) return false;
    const std::uint32_t cam_count = m.read<std::uint32_t>(view_entry + 0x10);
    const GuestAddr view_cam_data = m.read<GuestAddr>(view_entry + 0x18);
    if (cam_count == 0 || cam_count > 128u || !is_valid_guest_obj_ptr(m, view_cam_data, kViewCameraDataBytes))
        return false;

    // Keep ViewEntry+0x390 bit 0 (f_8a1fd40 camera UBO upload) set, WITHOUT re-arming bit 3 (0x08).
    // Bit 3 is armed exactly once per eye pass by restore_display0_view_cleanup_bits before
    // rerecord_display0_sync so f_8a21860 releases shadow/light dynamic textures once (never twice).
    const std::uint8_t flags = m.read<std::uint8_t>(view_entry + 0x390);
    m.write<std::uint8_t>(view_entry + 0x390, static_cast<std::uint8_t>(flags | 0x01u));

    // Mark camera UBO entry 0 dirty (bit 0) so f_8a687fc does not early-return on Eye 1 after Eye 0 cleared it.
    const GuestAddr ubo_mgr = m.read<GuestAddr>(view_entry + 0x310);
    if (!is_valid_guest_obj_ptr(m, ubo_mgr, 0xc0)) return false;
    const std::uint32_t ubo_cnt = m.read<std::uint32_t>(ubo_mgr + 0xb0);
    const GuestAddr ubo_arr = m.read<GuestAddr>(ubo_mgr + 0xb8);
    if (ubo_cnt == 0 || ubo_cnt > 128u || !is_valid_guest_obj_ptr(m, ubo_arr, 0x80)) return false;
    const std::uint8_t ubo_flags = m.read<std::uint8_t>(ubo_arr);
    m.write<std::uint8_t>(ubo_arr, static_cast<std::uint8_t>(ubo_flags | 0x01u));
    return true;
}

struct NativeDisplayTargets {
    GuestAddr gfx_mgr = 0;
    GuestAddr renderer = 0;
    GuestAddr display0 = 0;
};

bool resolve_native_display_targets(GuestMemory& m, GuestAddr gfx_mgr, NativeDisplayTargets& out,
                                    int* out_fail_step = nullptr) {
    out = {};
    auto fail = [&](int step) {
        if (out_fail_step) *out_fail_step = step;
        return false;
    };
    if (!is_valid_guest_obj_ptr(m, gfx_mgr, 0x5b0)) return fail(1);
    // Sys::GfxMgr::draw (f_8a6e270) only draws when (GfxMgr+0x554 & 3) == 3.
    if ((m.read<std::uint32_t>(gfx_mgr + 0x554) & 3u) != 3u) return fail(2);

    if (!m.contains(kRenderCamMgrGot, 8)) return fail(3);
    const GuestAddr r_slot = m.read<GuestAddr>(kRenderCamMgrGot);
    if (!is_valid_guest_obj_ptr(m, r_slot, 8)) return fail(4);
    const GuestAddr renderer = m.read<GuestAddr>(r_slot);
    if (!is_valid_guest_obj_ptr(m, renderer, 0x580)) return fail(5);
    // Keep ARMS's native mDrawMode == 1 (Parallel DisplayList mode) everywhere to preserve proper
    // per-render-step culling (layer->vtable[+0x70]) and DynamicTextureAllocator lifetime balance.
    if (m.read<std::uint8_t>(renderer + 0x1bc) != 1u) return fail(6);

    const std::uint8_t frame_cnt = m.read<std::uint8_t>(renderer + 0x57a);
    const std::uint8_t frame_div = m.read<std::uint8_t>(renderer + 0x57b);
    if (frame_div != 0u && (frame_cnt % frame_div) != 0u) return fail(7);

    const std::uint32_t display_count = m.read<std::uint32_t>(renderer + 0x30);
    const GuestAddr displays_arr = m.read<GuestAddr>(renderer + 0x38);
    if (display_count == 0u || display_count > 16u || !is_valid_guest_obj_ptr(m, displays_arr, 8)) return fail(8);

    const GuestAddr display0 = m.read<GuestAddr>(displays_arr);
    if (!is_valid_guest_obj_ptr(m, display0, 0x1010)) return fail(9);
    const std::uint32_t layer_cnt = m.read<std::uint32_t>(display0 + 0xcb8);
    const GuestAddr layers_arr = m.read<GuestAddr>(display0 + 0xcc0);
    const GuestAddr disp_jobs = m.read<GuestAddr>(display0 + 0xcd0);
    if (layer_cnt == 0u || layer_cnt > 128u || !is_valid_guest_obj_ptr(m, layers_arr, layer_cnt * 8ull) ||
        !is_valid_guest_obj_ptr(m, disp_jobs, 0x70))
        return fail(10);

    // Validate every layer entry and its +0xc0/+0xc8/+0xd0 DisplayListJob pointers before touching Display0.
    for (std::uint32_t i = 0; i < layer_cnt; ++i) {
        const GuestAddr layer = m.read<GuestAddr>(layers_arr + i * 8ull);
        if (!is_valid_guest_obj_ptr(m, layer, 0x100)) return fail(11);
        const GuestAddr vt = m.read<GuestAddr>(layer);
        if (!is_valid_vtable_ptr(m, vt) || !m.contains(vt + 0x90, 8)) return fail(12);
        const GuestAddr j0 = m.read<GuestAddr>(layer + 0xc0);
        const GuestAddr j1 = m.read<GuestAddr>(layer + 0xc8);
        const GuestAddr j2 = m.read<GuestAddr>(layer + 0xd0);
        if (!is_valid_guest_obj_ptr(m, j0, 0x38) || !is_valid_guest_obj_ptr(m, j1, 0x38) ||
            !is_valid_guest_obj_ptr(m, j2, 0x38))
            return fail(13);
    }

    out.gfx_mgr = gfx_mgr;
    out.renderer = renderer;
    out.display0 = display0;
    return true;
}

// Ensures the active 3D match arena layer is present and fully initialized inside Display0's layer list
// before draining worker threads or running synchronous Display0 dual-eye re-recording during transitions.
bool display0_has_active_3d_match_layer(const VrBridge& b, GuestMemory& m, GuestAddr display0) {
    if (!is_valid_guest_obj_ptr(m, display0, 0x1010)) return false;
    const std::uint32_t layer_cnt = m.read<std::uint32_t>(display0 + 0xcb8);
    const GuestAddr layers_arr = m.read<GuestAddr>(display0 + 0xcc0);
    if (layer_cnt == 0u || layer_cnt > 128u || !is_valid_guest_obj_ptr(m, layers_arr, layer_cnt * 8ull)) return false;
    for (std::uint32_t i = 0; i < layer_cnt; ++i) {
        const GuestAddr layer = m.read<GuestAddr>(layers_arr + i * 8ull);
        if (match_active_3d_gfx_layer(b, m, layer)) return true;
    }
    return false;
}

void drain_proc_calc_workers_once(VrBridge& b, const GuestContext& c, GuestMemory& m, GuestAddr gfx_mgr) {
    const std::uint32_t flags = m.read<std::uint32_t>(gfx_mgr + 0x554);
    if ((flags & 0x80u) == 0u) {
        // Mirror Sys::GfxMgr::draw (f_8a6e270:L_8a6e2e0): mark bit 7 and run f_8a6f794(GfxMgr)
        // so all procCalc_ worker threads finish cleanly before main thread re-records DisplayLists.
        m.write<std::uint32_t>(gfx_mgr + 0x554, (flags & ~0xc0u) | 0x80u);
        GuestContext tmp = c;
        tmp.x[0] = gfx_mgr;
        b.dispatcher->call(kGfxMgrFinishCalcDraw, tmp);
    }
}

// Prepares Display0's active 3D scene state before each synchronous re-record pass (Eye 0 and Eye 1):
// 1. Restores ViewEntry+0x390 bit 3 (0x08) on active 3D GfxLayers so f_8a21860 frees dynamic textures cleanly.
// 2. Clears ZPrePass bit 0x80 on every DrawItem+0xc across all 5 cull DrawLists at *(ViewEntry+0x3a8).
//    In ARMS's 3D pipeline, Model(ZPrePass) (f_8a25b54 -> f_8a14240) latches bit 0x80 on each cull item;
//    f_8a1233c then disables depth writes and forces depthFunc=EQUAL for flagged items. Without clearing
//    bit 0x80 before re-recording, ZPrePass writes zero depth and Model(GBuffer/Opa+AlphaMask) discards
//    100% of opaque 3D geometry (arena & fighters), leaving uninitialized G-buffer VRAM noise behind UI/FX.
//
// IMPORTANT: Never reset DrawScratchMgr (*(*0x9588cf8), f_8a74314) here! During procCalc_, model culling
// (f_8a52548..f_8a56140 -> f_8a7ee40/f_8a7ef48) writes live 0x30-byte shape draw-batch records (each holding
// an agl::UniformBlock* at +0x10) starting at mgr[core].cpu_base and advances mgr[core].cpu_cur past them.
// During draw, f_8a13210 -> f_8a17988 uses the free tail [cpu_cur, cpu_base + cpu_size) as ephemeral scratch
// for 6-byte submesh ranges WITHOUT advancing cpu_cur. Rewinding cpu_cur back to buf_base causes f_8a17988
// to overwrite live UniformBlock* pointers with 6-byte submesh tuples (e.g. 0x2000f0000 / 0x100120000).
void prepare_display0_for_sync_rerecord(GuestMemory& m, GuestAddr display0) {
    if (!is_valid_guest_obj_ptr(m, display0, 0x1010)) return;
    const std::uint32_t layer_cnt = m.read<std::uint32_t>(display0 + 0xcb8);
    const GuestAddr layers_arr = m.read<GuestAddr>(display0 + 0xcc0);
    if (layer_cnt == 0u || layer_cnt > 128u || !is_valid_guest_obj_ptr(m, layers_arr, layer_cnt * 8ull)) return;

    GuestAddr seen_scenes[16] = {};
    std::uint32_t seen_scene_cnt = 0;

    for (std::uint32_t i = 0; i < layer_cnt; ++i) {
        const GuestAddr layer = m.read<GuestAddr>(layers_arr + i * 8ull);
        if (!is_valid_guest_obj_ptr(m, layer, 0x10a0) || !is_gfx_layer_vtable(m, layer)) continue;
        const GuestAddr scene_draw = m.read<GuestAddr>(layer + 0x1030);
        const std::int8_t view_idx = m.read<std::int8_t>(layer + 0x1098);
        if (view_idx < 0 || !is_valid_guest_obj_ptr(m, scene_draw, 0x110)) continue;
        const std::uint32_t view_count = m.read<std::uint32_t>(scene_draw + 0xf8);
        const GuestAddr views_arr = m.read<GuestAddr>(scene_draw + 0x100);
        const std::uint32_t vidx = static_cast<std::uint32_t>(view_idx);
        if (vidx >= view_count || view_count > 64u || !is_valid_guest_obj_ptr(m, views_arr, (vidx + 1ull) * 0x3e8ull))
            continue;
        const GuestAddr view_entry = views_arr + vidx * 0x3e8ull;
        const std::uint8_t vf = m.read<std::uint8_t>(view_entry + 0x390);
        if ((vf & 0x01u) != 0u) {
            m.write<std::uint8_t>(view_entry + 0x390, static_cast<std::uint8_t>(vf | 0x08u));
        }

        bool already_seen = false;
        for (std::uint32_t s = 0; s < seen_scene_cnt; ++s) {
            if (seen_scenes[s] == scene_draw) {
                already_seen = true;
                break;
            }
        }
        if (!already_seen && seen_scene_cnt < 16u) seen_scenes[seen_scene_cnt++] = scene_draw;
    }

    std::uint32_t cleared_zprepass_items = 0;
    for (std::uint32_t s = 0; s < seen_scene_cnt; ++s) {
        const GuestAddr scene_draw = seen_scenes[s];
        const std::uint32_t view_count = m.read<std::uint32_t>(scene_draw + 0xf8);
        const GuestAddr views_arr = m.read<GuestAddr>(scene_draw + 0x100);
        if (view_count == 0u || view_count > 64u || !is_valid_guest_obj_ptr(m, views_arr, view_count * 0x3e8ull))
            continue;
        for (std::uint32_t v = 0; v < view_count; ++v) {
            const GuestAddr view_entry = views_arr + v * 0x3e8ull;
            const GuestAddr cull_lists = m.read<GuestAddr>(view_entry + 0x3a8);
            if (!is_valid_guest_obj_ptr(m, cull_lists, 5ull * 0x40ull)) continue;
            for (std::uint32_t k = 0; k < 5u; ++k) {
                const GuestAddr dl = cull_lists + k * 0x40ull;
                const GuestAddr items_arr = m.read<GuestAddr>(dl + 0x28);
                const std::uint32_t cap = m.read<std::uint32_t>(dl + 0x38);
                const std::uint32_t cnt = m.read<std::uint32_t>(dl + 0x3c);
                if (cnt == 0u || cnt > 65536u || (cap != 0u && cnt > cap)) continue;
                if (!is_valid_guest_obj_ptr(m, items_arr, cnt * 8ull)) continue;
                for (std::uint32_t j = 0; j < cnt; ++j) {
                    const GuestAddr item = m.read<GuestAddr>(items_arr + j * 8ull);
                    if (!is_valid_guest_obj_ptr(m, item, 0x10)) continue;
                    const std::uint8_t fl = m.read<std::uint8_t>(item + 0xc);
                    if ((fl & 0x80u) != 0u) {
                        m.write<std::uint8_t>(item + 0xc, static_cast<std::uint8_t>(fl & 0x7fu));
                        ++cleared_zprepass_items;
                    }
                }
            }
        }
    }

    static bool logged_zprepass_clear = false;
    if (!logged_zprepass_clear && cleared_zprepass_items > 0u) {
        logged_zprepass_clear = true;
        log("VR stereo 3D prep: cleared ZPrePass bit0x80 on %u cull items", cleared_zprepass_items);
    }
}

bool rerecord_display0_sync(VrBridge& b, GuestContext& c, GuestMemory& m, const NativeDisplayTargets& tgt,
                            std::uint32_t* out_dl_count = nullptr) {
    // 0. Restore ViewEntry cleanup bits and clear ZPrePass bit 0x80 on cull items (keeping DrawScratchMgr intact).
    prepare_display0_for_sync_rerecord(m, tgt.display0);
    // Execute Display0 re-recording directly on `c` (saving/restoring `saved`) so `current_guest_context()`
    // always reflects live PC/LR/SP/registers if any guest fault occurs during synchronous re-recording.
    const GuestContext saved = c;
    // 1. Reset DisplayListMgr per-thread command/control offsets & slot counter (advanceRing = 0).
    c = saved;
    c.x[0] = tgt.renderer + 0x80;
    c.x[1] = 0;
    b.dispatcher->call(kDisplayListMgrReset, c);
    // 2. Clear Display0's recorded DisplayList count (+0xfc8) while keeping its layer list (+0xcb8) intact.
    m.write<std::uint32_t>(tgt.display0 + 0xfc8, 0u);
    // 3. Synchronously execute all +0xc0, +0xc8, and display pre/post jobs on the main thread (jobList = 0).
    c = saved;
    c.x[0] = tgt.display0;
    c.x[1] = 0;
    b.dispatcher->call(kDisplayRecordDrawJobs, c);
    // 4. Synchronously execute all +0xd0 post-layer jobs on the main thread (jobList = 0).
    c = saved;
    c.x[0] = tgt.display0;
    c.x[1] = 0;
    b.dispatcher->call(kDisplayRecordPostJobs, c);
    // 5. Sort Display0's recorded DisplayLists (f_89f423c -> f_89f4f38).
    c = saved;
    c.x[0] = tgt.display0;
    b.dispatcher->call(kDisplaySortLists, c);
    c = saved;
    nvn::set_vr_layer_record_kind(0u);
    const std::uint32_t dl_count = m.read<std::uint32_t>(tgt.display0 + 0xfc8);
    if (out_dl_count) *out_dl_count = dl_count;
    return dl_count > 0u;
}

struct ScopedVrHudCapture {
    explicit ScopedVrHudCapture(bool enable) : active(enable) {
        if (active) {
            nvn::set_vr_hud_capture_mode(true, 0);
            nvn::set_vr_stereo_ubo_snapshot(true);
        }
    }
    void set_eye(int eye) {
        if (active) nvn::set_vr_hud_capture_mode(true, eye);
    }
    ~ScopedVrHudCapture() {
        nvn::set_vr_layer_record_kind(0);
        if (active) {
            nvn::set_vr_hud_capture_mode(false, 0);
            nvn::set_vr_stereo_ubo_snapshot(false);
        }
    }
    bool active = false;
};

struct ScopedStereoRerecord {
    VrBridge& b;
    explicit ScopedStereoRerecord(VrBridge& bridge) : b(bridge) {
        b.stereo_rerecording.store(true, std::memory_order_release);
    }
    ~ScopedStereoRerecord() {
        b.stereo_rerecording.store(false, std::memory_order_release);
        nvn::set_vr_layer_record_kind(0u);
    }
};

void apply_pose_fov_to_snapshot(VrBridge& b, const GuestContext& c, GuestMemory& m, GuestAddr snap,
                                const Mat34& eye_view, const PerspectiveParams& pp) {
    if (!snap || !m.contains(snap, kCameraSnapshotBytes)) return;
    if (b.has_proj_template) {
        m.write(b.scratch + kViewEye, eye_view);
        write_perspective(m, b.scratch + kProjObj, pp);
        GuestContext tmp = c;
        tmp.x[0] = snap;
        tmp.x[1] = b.scratch + kViewEye;
        tmp.x[2] = b.scratch + kProjObj;
        b.dispatcher->call(from_ghidra(game::CameraSnapshot_setViewAndProjection), tmp);
    } else {
        m.write(snap + 0x00, eye_view);
        m.write(snap + 0x30, inverse_rigid(eye_view));
        m.write(snap + 0x60, perspective_matrix(pp));
        m.write<float>(snap + 0xe0, pp.near_z);
        m.write<float>(snap + 0xe4, pp.far_z);
        m.write<float>(snap + 0xe8, pp.fovy);
        m.write<float>(snap + 0xec, pp.aspect);
    }
}

void apply_eye_to_render_camera(VrBridge& b, const GuestContext& c, GuestMemory& m, const Pose& eye_pose_local,
                                const FovTan& eye_fov, float orig_near, float orig_far,
                                Mat34* out_view = nullptr, PerspectiveParams* out_pp = nullptr) {
    Mat34 eye_view{};
    PerspectiveParams pp{};
    compute_eye_camera(b, eye_pose_local, eye_fov, orig_near, orig_far, eye_view, pp);
    if (out_view) *out_view = eye_view;
    if (out_pp) *out_pp = pp;

    if (b.active_lookat_addr) write_lookat_camera(m, b.active_lookat_addr, eye_view);
    if (b.active_proj_addr) write_perspective(m, b.active_proj_addr, pp);
    if (b.active_snapshot_addr) apply_pose_fov_to_snapshot(b, c, m, b.active_snapshot_addr, eye_view, pp);
}

void write_view_camera_data_matrices(VrBridge& b, const GuestContext& c, GuestMemory& m, GuestAddr view_cam_data,
                                     const Mat34& eye_view, const PerspectiveParams& pp) {
    if (!view_cam_data || !m.contains(view_cam_data, kViewCameraDataBytes)) return;
    if (b.has_proj_template) {
        m.write(b.scratch + kViewEye, eye_view);
        write_perspective(m, b.scratch + kProjObj, pp);
        m.write<std::uint32_t>(b.scratch + kFakeViewCamMgr + 0x10, 1u);
        m.write<GuestAddr>(b.scratch + kFakeViewCamMgr + 0x18, view_cam_data);
        GuestContext tmp = c;
        tmp.x[0] = b.scratch + kFakeViewCamMgr;
        tmp.x[1] = 0;
        tmp.x[2] = b.scratch + kViewEye;  // prevView = curView (no spurious IPD motion blur between eyes)
        tmp.x[3] = b.scratch + kProjObj;
        tmp.x[4] = b.scratch + kViewEye;
        b.dispatcher->call(from_ghidra(game::ViewCameraMgr_setView), tmp);
    } else {
        m.write(view_cam_data + 0x00, eye_view);
        apply_pose_fov_to_snapshot(b, c, m, view_cam_data + 0x30, eye_view, pp);
    }
}

void apply_eye_to_view_camera_data(VrBridge& b, const GuestContext& c, GuestMemory& m, GuestAddr view_cam_data,
                                   const Pose& eye_pose_local, const FovTan& eye_fov, float orig_near, float orig_far,
                                   Mat34* out_eye_view = nullptr, PerspectiveParams* out_pp = nullptr) {
    if (!view_cam_data || !m.contains(view_cam_data, kViewCameraDataBytes)) return;
    Mat34 eye_view{};
    PerspectiveParams pp{};
    compute_eye_camera(b, eye_pose_local, eye_fov, orig_near, orig_far, eye_view, pp);
    if (out_eye_view) *out_eye_view = eye_view;
    if (out_pp) *out_pp = pp;
    write_view_camera_data_matrices(b, c, m, view_cam_data, eye_view, pp);
}

// Virtual CameraController::calc_ (0x80062b8): runs CameraController_update, inspects the active
// camera subclass vtable, transitions Cinema2D <-> FirstPerson6Dof, and builds the 6DOF anchor.
void hook_camera_controller_calc(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    const GuestAddr ctrl = c.x[0];
    b.dispatcher->call_original(from_ghidra(game::CameraController_calc), c);
    if (!b.xr || !b.xr->is_openxr() || !ctrl || !m.contains(ctrl + 0x42c, 0x200)) return;

    const std::uint8_t active_flag = m.read<std::uint8_t>(ctrl + 0x42c);
    const std::int32_t cam_idx = m.read<std::int32_t>(ctrl + 0x430);
    if (active_flag == 0 || cam_idx != 0) return;

    b.frames_since_cam_calc = 0;
    resolve_render_camera_targets(b, m, ctrl, static_cast<std::uint32_t>(cam_idx));

    const GuestAddr active_cam = m.read<GuestAddr>(ctrl + 0x458);
    const GuestAddr vt = (active_cam && m.contains(active_cam, 8)) ? m.read<GuestAddr>(active_cam) : 0;

    static GuestAddr last_logged_vt = 0;
    if (vt != last_logged_vt) {
        log("VR camera: vtable 0x%llx -> 0x%llx (active_cam=0x%llx, cam_idx=%d)",
            static_cast<unsigned long long>(last_logged_vt), static_cast<unsigned long long>(vt),
            static_cast<unsigned long long>(active_cam), cam_idx);
        last_logged_vt = vt;
    }

    static const bool force_fp = env_flag("ARMSVR_FORCE_FP");
    const bool pause_open = is_game_pause_menu_active(m);
    const bool want_fp = !pause_open && (is_player_gameplay_camera_vtable(vt) || (force_fp && vt != 0));
    if (!want_fp) {
        if (b.view_mode != VrViewMode::Cinema2D) {
            log("VR mode: FirstPerson6Dof -> Cinema2D (%s, cam_vt=0x%llx)", pause_open ? "pause menu" : "camera switch",
                static_cast<unsigned long long>(vt));
            if (b.xr) b.xr->recenter_cinema_quad();
        }
        clear_fp_camera_targets(b);
        return;
    }

    const GuestAddr snap = ctrl + 0x47c;
    if (!m.contains(snap, kCameraSnapshotBytes)) return;

    const Mat34 game_view = b.active_lookat_addr ? m.read<Mat34>(b.active_lookat_addr + 0x08) : m.read<Mat34>(snap);
    float orig_near = b.active_proj_addr ? m.read<float>(b.active_proj_addr + 0x98) : m.read<float>(snap + 0xe0);
    float orig_far = b.active_proj_addr ? m.read<float>(b.active_proj_addr + 0x9c) : m.read<float>(snap + 0xe4);
    sanitize_near_far(orig_near, orig_far);

    b.fp_input.game_view = game_view;
    b.fp_input.has_fighter_anchor = false;
    Vec3 cam_pos_dbg{};
    if (active_cam && m.contains(active_cam + 0x470, 0x200)) {
        const Vec3 cam_pos{m.read<float>(active_cam + 0x470), m.read<float>(active_cam + 0x474),
                           m.read<float>(active_cam + 0x478)};
        cam_pos_dbg = cam_pos;
        const Vec3 fighter_pos{m.read<float>(active_cam + 0x4E0), m.read<float>(active_cam + 0x4E4),
                               m.read<float>(active_cam + 0x4E8)};
        const Vec3 target_pos{m.read<float>(active_cam + 0x5FC), m.read<float>(active_cam + 0x600),
                              m.read<float>(active_cam + 0x604)};
        const float dx = fighter_pos.x - cam_pos.x;
        const float dy = fighter_pos.y - cam_pos.y;
        const float dz = fighter_pos.z - cam_pos.z;
        const float dist2 = dx * dx + dy * dy + dz * dz;
        const float fnorm2 =
            fighter_pos.x * fighter_pos.x + fighter_pos.y * fighter_pos.y + fighter_pos.z * fighter_pos.z;
        const float tx = target_pos.x - fighter_pos.x;
        const float tz = target_pos.z - fighter_pos.z;
        if (is_finite_vec3(fighter_pos) && is_finite_vec3(target_pos) && fnorm2 > 1e-4f &&
            dist2 < 500.0f * 500.0f && (tx * tx + tz * tz) > 1e-3f) {
            b.fp_input.fighter_pos = fighter_pos;
            b.fp_input.target_pos = target_pos;
            b.fp_input.has_fighter_anchor = true;
        }
    }

    const XrFrame cur = b.snapshot_vr_frame();
    const bool entering_fp = (b.view_mode != VrViewMode::FirstPerson6Dof);
    if (entering_fp) {
        b.fp_config = load_fp_config();
        b.world_scale = b.fp_config.world_scale;
        if (cur.valid) {
            // Full 3D seated/standing origin + room yaw recenter so eye height starts cleanly at
            // cfg.eye_height_m and forward look aligns dead-center with the rival while preserving full 6DOF.
            std::lock_guard<std::mutex> lk(b.frame_mu);
            b.seated_origin = cur.head_pose.position;
            b.seated_yaw = pose_yaw_radians(cur.head_pose.orientation);
            b.has_seated_origin = true;
        }
        log("VR mode: Cinema2D -> FirstPerson6Dof (cam_vt=0x%llx, fighter_anchor=%d, fighter=(%.1f,%.1f,%.1f), "
            "target=(%.1f,%.1f,%.1f), cam3p=(%.1f,%.1f,%.1f), rc=0x%llx, lookat=0x%llx, proj=0x%llx, scale=%.1f, "
            "eyeH=%.2fm, fwd=%.2fm)",
            static_cast<unsigned long long>(vt), b.fp_input.has_fighter_anchor ? 1 : 0, b.fp_input.fighter_pos.x,
            b.fp_input.fighter_pos.y, b.fp_input.fighter_pos.z, b.fp_input.target_pos.x, b.fp_input.target_pos.y,
            b.fp_input.target_pos.z, cam_pos_dbg.x, cam_pos_dbg.y, cam_pos_dbg.z,
            static_cast<unsigned long long>(b.active_render_cam), static_cast<unsigned long long>(b.active_lookat_addr),
            static_cast<unsigned long long>(b.active_proj_addr), b.fp_config.world_scale, b.fp_config.eye_height_m,
            b.fp_config.head_forward_offset_m);
    }

    b.view_mode = VrViewMode::FirstPerson6Dof;
    b.fp_anchor_view = first_person_anchor_view(b.fp_input, b.fp_config);
    b.has_fp_anchor = true;
    b.active_snapshot_addr = snap;
    b.fp_orig_near = orig_near;
    b.fp_orig_far = orig_far;

    if (cur.valid) {
        const FovTan ufov = union_fov_tan(cur.eye_fov[0], cur.eye_fov[1]);
        apply_eye_to_render_camera(b, c, m, cur.head_pose, ufov, orig_near, orig_far);
    }
}

// Virtual agl::lyr::Layer::preDrawImpl (vtable +0x40, guest 0x89fa130): called right BEFORE a layer's
// render-step draw methods execute. Strictly gated on stereo_rerecording (active only on the main thread
// after worker drain + GPU idle) so procCalc_ workers never race into VR stereo tagging.
void hook_layer_draw(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    if (b.stereo_rerecording.load(std::memory_order_acquire) && b.xr && b.xr->is_openxr() &&
        b.view_mode.load(std::memory_order_relaxed) == VrViewMode::FirstPerson6Dof &&
        is_valid_guest_obj_ptr(m, c.x[0], 8)) {
        const bool is_3d = is_gfx_layer_vtable(m, c.x[0]);
        const bool is_active_3d = is_3d && match_active_3d_gfx_layer(b, m, c.x[0]);
        const std::uint8_t kind = is_3d ? 1u : 2u;
        static std::uint32_t logged_layer_kinds = 0;
        const std::uint32_t bit = 1u << ((b.eye & 1) * 2 + (is_3d ? 0 : 1));
        if (!(logged_layer_kinds & bit)) {
            logged_layer_kinds |= bit;
            const GuestAddr vt = m.read<GuestAddr>(c.x[0]);
            log("VR stereo layer: eye=%d kind=%u (%s) layer=0x%llx vt=0x%llx active3d=%d", b.eye,
                static_cast<unsigned>(kind), is_3d ? "3D" : "2D_HUD", static_cast<unsigned long long>(c.x[0]),
                static_cast<unsigned long long>(vt), is_active_3d ? 1 : 0);
        }
        nvn::set_vr_layer_record_kind(kind);
        b.dispatcher->call_original(from_ghidra(game::Layer_draw), c);
        return;
    }
    b.dispatcher->call_original(from_ghidra(game::Layer_draw), c);
}

// Virtual agl::lyr::Layer::postDrawImpl (vtable +0x68, guest 0x89fa74c): clears the active layer tag
// once the layer's draw methods and post-draw commands finish.
void hook_layer_post_draw(GuestContext& c, GuestMemory&) {
    VrBridge& b = *g_bridge;
    b.dispatcher->call_original(from_ghidra(game::Layer_postDraw), c);
    if (b.stereo_rerecording.load(std::memory_order_acquire)) {
        nvn::set_vr_layer_record_kind(0u);
    }
}

// Virtual agl::lyr::DisplayListJob::invoke (vtable +0x10, guest 0x89e5d1c): invoked for every layer job
// (+0xc0, +0xc8, +0xd0) and display pre/post job. In FirstPerson6Dof stereo mode:
// 1. Tags 3D vs 2D UI commands during synchronous Eye 0 re-recording, and completely skips 2D UI/HUD layer
//    recording on Eye 1 (floating HUD is already captured on Eye 0).
// 2. Skips redundant procCalc_ worker Display0 recording when stereo sync re-recording is active (otherwise
//    the game records Display0 three times per 60 Hz tick and discards the entire worker recording).
void hook_display_list_job_invoke(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    if (b.xr && b.xr->is_openxr() &&
        b.view_mode.load(std::memory_order_relaxed) == VrViewMode::FirstPerson6Dof &&
        is_valid_guest_obj_ptr(m, c.x[0], 0x38)) {
        if (b.stereo_rerecording.load(std::memory_order_acquire)) {
            const GuestAddr layer = m.read<GuestAddr>(c.x[0] + 0x20);
            if (layer) {
                const bool is_3d = is_gfx_layer_vtable(m, layer);
                if (!is_3d && b.eye == 1) {
                    static bool logged_eye1_ui_skip = false;
                    if (!logged_eye1_ui_skip) {
                        logged_eye1_ui_skip = true;
                        log("VR stereo opt: skipping 2D UI/HUD layer recording on Eye 1 (layer=0x%llx, vt=0x%llx)",
                            static_cast<unsigned long long>(layer),
                            static_cast<unsigned long long>(m.read<GuestAddr>(layer)));
                    }
                    return;
                }
                nvn::set_vr_layer_record_kind(is_3d ? 1u : 2u);
            } else {
                nvn::set_vr_layer_record_kind(0u);
            }
            b.dispatcher->call_original(kDisplayListJobInvoke, c);
            nvn::set_vr_layer_record_kind(0u);
            return;
        }
        static const bool skip_worker_dl = (env_int("ARMSVR_VR_SKIP_WORKER_DL", 1) != 0);
        if (skip_worker_dl && b.has_fp_anchor) {
            const GuestAddr active_disp0 = b.stereo_active_display0.load(std::memory_order_acquire);
            if (active_disp0 != 0 && m.read<GuestAddr>(c.x[0] + 0x28) == active_disp0) {
                static bool logged_worker_skip = false;
                if (!logged_worker_skip) {
                    logged_worker_skip = true;
                    log("VR stereo opt: skipping redundant procCalc worker Display0 recording (display0=0x%llx)",
                        static_cast<unsigned long long>(active_disp0));
                }
                return;
            }
        }
    }
    b.dispatcher->call_original(kDisplayListJobInvoke, c);
}

// Virtual GfxLayer::drawStep_ (guest 0x89faaa4, 0 direct callers): dispatches every 3D scene render step
// (GBuffer, lighting, opaque, transparent, particles, post-process). Injects exact Eye 0 / Eye 1 6DOF
// view, asymmetric OpenXR projection, and frustum culling planes into ViewCameraData[0] and marks the
// per-eye camera UBO dirty (bit 0 only). Strictly gated on stereo_rerecording so procCalc_ workers never race.
void hook_gfx_layer_draw(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    if (b.stereo_rerecording.load(std::memory_order_acquire) && b.xr && b.xr->is_openxr() &&
        b.view_mode.load(std::memory_order_relaxed) == VrViewMode::FirstPerson6Dof && b.has_fp_anchor &&
        b.stereo_rendered_frame.valid) {
        const GuestAddr layer = c.x[0];
        const GuestAddr step_info = c.x[1];
        GuestAddr scene_draw = 0;
        GuestAddr view_entry = 0;
        GuestAddr view_cam_data = 0;
        bool rc_match = false;
        if (match_active_3d_gfx_layer(b, m, layer, &scene_draw, &view_entry, &view_cam_data, &rc_match)) {
            // Keep FirstPerson6Dof latched while the active match 3D camera is still rendering
            // (e.g. tutorial banners or popups that pause CameraController::calc_ without opening PauseMenu).
            if (rc_match) b.frames_since_cam_calc = 0;

            if (!b.stereo_has_saved_vcd) {
                std::memcpy(b.stereo_saved_vcd.data(), m.host(view_cam_data), kViewCameraDataBytes);
                b.stereo_view_entry = view_entry;
                b.stereo_view_cam_data = view_cam_data;
                b.stereo_view_flags = m.read<std::uint8_t>(view_entry + 0x390);
                b.stereo_has_saved_vcd = true;
            }

            const int e = std::clamp(b.eye, 0, 1);
            const std::uint32_t step =
                (step_info && m.contains(step_info, 4)) ? m.read<std::uint32_t>(step_info) : 0xFFu;

            // Only update ViewCameraData + mark camera UBO dirty on step <= 1 or the first time we touch
            // this view_entry for eye `e` (steps 2..15 of the same eye share the identical view/projection,
            // saving ~15-18 redundant guest ViewCameraMgr_setView matrix/frustum calls per eye!).
            const bool need_apply_vcd =
                (step <= 1u) || (b.stereo_applied_vcd_eye != e) || (b.stereo_applied_view_entry != view_entry);
            if (need_apply_vcd) {
                Mat34 eye_view{};
                PerspectiveParams pp{};
                float orig_near = b.fp_orig_near;
                if (b.stereo_cached_cam_eye == e) {
                    eye_view = b.stereo_cached_eye_view;
                    pp = b.stereo_cached_eye_pp;
                    write_view_camera_data_matrices(b, c, m, view_cam_data, eye_view, pp);
                } else {
                    orig_near = m.read<float>(view_cam_data + 0x110);
                    float orig_far = m.read<float>(view_cam_data + 0x114);
                    if (!std::isfinite(orig_near) || orig_near <= 1e-4f || orig_near > 1000.0f)
                        orig_near = b.fp_orig_near;
                    if (!std::isfinite(orig_far) || orig_far <= orig_near + 1.0f || orig_far > 1e7f)
                        orig_far = b.fp_orig_far;
                    apply_eye_to_view_camera_data(b, c, m, view_cam_data, b.stereo_rendered_frame.eye_pose[e],
                                                  b.stereo_rendered_frame.eye_fov[e], orig_near, orig_far, &eye_view, &pp);
                }
                const bool ubo_ready = force_dirty_view_entry_ubo(m, view_entry);
                b.stereo_applied_vcd_eye = e;
                b.stereo_applied_view_entry = view_entry;

                // Step 0 (f_8a1fbf0) does not read the camera UBO; step 1 (f_8a1fd40) natively calls
                // ViewCameraMgr_updateUbo (f_8a13544). Only run the fallback if step 1 was skipped (step > 1).
                bool need_early_ubo = false;
                if (step >= 1u) {
                    need_early_ubo = (b.stereo_last_vcd_eye != e && step > 1u);
                    b.stereo_last_vcd_eye = e;
                }
                if (need_early_ubo && ubo_ready && m.contains(scene_draw + 0x5878, 4)) {
                    const std::uint32_t ubo_flag = (m.read<std::uint32_t>(scene_draw + 0x5878) >> 2) & 1u;
                    GuestContext ubo_ctx = c;
                    ubo_ctx.x[0] = view_entry;
                    ubo_ctx.x[1] = ubo_flag;
                    b.dispatcher->call(from_ghidra(game::ViewCameraMgr_updateUbo), ubo_ctx);
                    force_dirty_view_entry_ubo(m, view_entry);
                }

                static std::uint32_t logged_eyes = 0;
                if (!(logged_eyes & (1u << e))) {
                    logged_eyes |= (1u << e);
                    const Mat34 ew = inverse_rigid(eye_view);
                    log("VR stereo 3D: GfxLayer eye=%d step=%u viewCam=0x%llx rcMatch=%d near=%.2f->%.2f "
                        "fovy=%.1fdeg aspect=%.3f off=(%.3f,%.3f) eyePos=(%.2f,%.2f,%.2f)",
                        e, step, static_cast<unsigned long long>(view_cam_data), rc_match ? 1 : 0, orig_near, pp.near_z,
                        pp.fovy * 57.2957795f, pp.aspect, pp.off_x, pp.off_y, ew[3], ew[7], ew[11]);
                }
            }

            // On Eye 1, optionally skip DepthShadow + StaticDepthShadow regeneration in step 2 (f_8a1fdec) by
            // clearing ARMS's native shadow-render bit (ViewEntry+0x390 bit 2 = 0x04) for the duration of step 2,
            // then immediately restoring it so steps 4..9 sample Eye 0's freshly rendered shadow maps cleanly.
            // DynamicTexture view setup (f_8a3cb18) does not depend on bit 2 and stays balanced with f_8a21860.
            const bool skip_eye1_shadows = host_vr_skip_eye1_shadows();
            bool masked_eye1_shadows = false;
            if (e == 1 && step == 2u && skip_eye1_shadows && is_valid_guest_obj_ptr(m, view_entry, 0x3e8)) {
                const std::uint8_t vf = m.read<std::uint8_t>(view_entry + 0x390);
                if ((vf & 0x04u) != 0u) {
                    m.write<std::uint8_t>(view_entry + 0x390, static_cast<std::uint8_t>(vf & ~0x04u));
                    masked_eye1_shadows = true;
                    static bool logged_eye1_shadow_skip = false;
                    if (!logged_eye1_shadow_skip) {
                        logged_eye1_shadow_skip = true;
                        log("VR stereo opt: skipping DepthShadow regeneration on Eye 1 (reusing Eye 0 shadow maps, viewEntry=0x%llx)",
                            static_cast<unsigned long long>(view_entry));
                    }
                }
            }

            b.dispatcher->call_original(from_ghidra(game::GfxLayer_drawStep), c);
            if (masked_eye1_shadows) {
                const std::uint8_t vf = m.read<std::uint8_t>(view_entry + 0x390);
                m.write<std::uint8_t>(view_entry + 0x390, static_cast<std::uint8_t>(vf | 0x04u));
            }
            return;
        } else {
            static bool logged_mismatch = false;
            if (!logged_mismatch && is_valid_guest_obj_ptr(m, layer, 0x10a0) && is_gfx_layer_vtable(m, layer)) {
                const GuestAddr sd = m.read<GuestAddr>(layer + 0x1030);
                const int vidx = static_cast<int>(m.read<std::int8_t>(layer + 0x1098));
                if (vidx == 0 && is_valid_guest_obj_ptr(m, sd, 0x110)) {
                    logged_mismatch = true;
                    const std::uint32_t vc = m.read<std::uint32_t>(sd + 0xf8);
                    const GuestAddr va = m.read<GuestAddr>(sd + 0x100);
                    const std::uint32_t cc = is_valid_guest_obj_ptr(m, va, 0x3e8) ? m.read<std::uint32_t>(va + 0x10) : 0u;
                    const GuestAddr vrc = is_valid_guest_obj_ptr(m, va, 0x3e8) ? m.read<GuestAddr>(va + 0x398) : 0u;
                    log("VR stereo 3D: GfxLayer mismatch diag layer=0x%llx sd=0x%llx vc=%u cc=%u vrc=0x%llx active_rc=0x%llx",
                        static_cast<unsigned long long>(layer), static_cast<unsigned long long>(sd), vc, cc,
                        static_cast<unsigned long long>(vrc), static_cast<unsigned long long>(b.active_render_cam));
                }
            }
        }
    }

    b.dispatcher->call_original(from_ghidra(game::GfxLayer_drawStep), c);
}

// Render-step delegate for Layer_3D (vt=0x9426f40, guest 0x80d2068, 0 direct callers):
// - step 12 (0xC): dynamic resolution / FX state toggle
// - step 13 (0xD): invokes f_8bac4d0 (eui::Screen::draw) for Layer_3D-assigned nn::ui2d layouts
//                  (PlayerGauge3DDisplay = enemy health bar, PlayerTargetCursorDisplay). Because nn::ui2d
//                  renders flat 2D screen-space quads using positions pre-projected once during procCalc_,
//                  letting step 13 draw directly into Eye 0 and Eye 1 burns identical flat screen coordinates
//                  into both eyes' asymmetric OpenXR frustums, producing a doubled enemy health bar.
// - step 14 (0xE): 3D post-scene particles (f_80d2158, uses per-eye LookAtCamera/Projection).
// Redirect step 13 to the floating 2.4 m OpenXR HUD Quad (kind=2) on Eye 0 and skip it on Eye 1.
void hook_gfx_layer_3d_custom_step(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    if (b.stereo_rerecording.load(std::memory_order_acquire) && b.xr && b.xr->is_openxr() &&
        b.view_mode.load(std::memory_order_relaxed) == VrViewMode::FirstPerson6Dof &&
        is_valid_guest_obj_ptr(m, c.x[1], 4)) {
        const std::uint32_t step = m.read<std::uint32_t>(c.x[1]);
        if (step == 13u) {
            if (b.eye == 1) {
                static bool logged_skip_e1 = false;
                if (!logged_skip_e1) {
                    logged_skip_e1 = true;
                    log("VR stereo HUD: skipping Layer_3D step 13 eui layouts on Eye 1 (prevents double enemy health bar)");
                }
                return;
            }
            static bool logged_redir_e0 = false;
            if (!logged_redir_e0) {
                logged_redir_e0 = true;
                log("VR stereo HUD: redirecting Layer_3D step 13 eui layouts (enemy health bar) to floating HUD quad on Eye 0");
            }
            nvn::set_vr_layer_record_kind(2u);
            b.dispatcher->call_original(kGfxLayer3DCustomStep, c);
            nvn::set_vr_layer_record_kind(1u);
            return;
        }
    }
    b.dispatcher->call_original(kGfxLayer3DCustomStep, c);
}

// Virtual UiTransitionPage::calc (vtable 0x952ac08 slot +0xa8, guest 0x86c2e68):
// Runs on UIJob during Fighter Select -> Stage/Match transitions. Its body unconditionally calls
// f_872c218(this + 0x210) which dereferences *(this + 0x210) at 0x872c230 without a NULL check;
// if the page's sub-state machine is NULL (e.g. cleared by f_872c178 on exit or skipped on entry),
// run f_86ab284(this) safely and return instead of faulting at 0x0.
void hook_ui_transition_page_calc(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    const GuestAddr self = c.x[0];
    if (self && m.contains(self + 0x210, 8) && m.read<GuestAddr>(self + 0x210) == 0) {
        static std::uint32_t guard_logs = 0;
        if (guard_logs++ < 5u) {
            log("VR UI guard: prevented null StateMachine deref in 0x86c2e68 (self=0x%llx)",
                static_cast<unsigned long long>(self));
        }
        GuestContext tmp = c;
        b.dispatcher->call(from_ghidra(game::UiPage_tryLateInit), tmp);
        if (m.read<GuestAddr>(self + 0x210) == 0) return;
    }
    b.dispatcher->call_original(from_ghidra(game::UiTransitionPage_calc), c);
}

bool is_valid_xlink_container(const GuestMemory& m, GuestAddr root) {
    if (!is_valid_guest_obj_ptr(m, root, 0x30)) return false;
    const GuestAddr vt = m.read<GuestAddr>(root);
    if (!is_valid_vtable_ptr(m, vt) || !m.contains(vt, 0x30)) return false;
    const GuestAddr destroy_fn = m.read<GuestAddr>(vt + 0x18);
    const GuestAddr calc_fn = m.read<GuestAddr>(vt + 0x28);
    return is_valid_guest_code_ptr(destroy_fn) && is_valid_guest_code_ptr(calc_fn);
}

// Sanitizes active xlink2::Event entries under System::getLock() before Event::calc (f_8ad2d98) runs:
// 1. Pre-executes Event::reEmit_ (f_8ad2a44) when bit 0x40 is set and bit 0x10 is clear; f_8ad2a44 frees
//    the old mRootContainer (+0x58) to sead::UnitHeap without nulling +0x58, so if createRootContainer_
//    (f_8ad2244) returns nullptr it leaves +0x58 dangling at a freed UnitHeap block whose free-list link
//    points to a previously-faded AssetContainer with 0xbf80000000000000 (-1.0f) at +0x28.
// 2. Clears any dangling/corrupted mRootContainer (+0x58) whose vtable is no longer in main.elf rodata.
void sanitize_xlink_user_events(VrBridge& b, const GuestContext& c, GuestMemory& m, GuestAddr user_inst) {
    const GuestAddr sentinel = user_inst + 0x08ull;
    GuestAddr node = m.read<GuestAddr>(user_inst + 0x10ull);
    if (node == sentinel || !is_valid_guest_obj_ptr(m, node, 0x10)) return;
    const std::int64_t node_offset = static_cast<std::int64_t>(m.read<std::int32_t>(user_inst + 0x1cull));
    if (node_offset < 0 || node_offset > 0x80) return;

    static std::atomic<std::uint32_t> guard_logs{0};
    for (std::uint32_t iter = 0; iter < 512u && node != sentinel; ++iter) {
        if (!is_valid_guest_obj_ptr(m, node, 0x10)) break;
        const GuestAddr next_node = m.read<GuestAddr>(node + 0x08ull);
        const GuestAddr ev = node - static_cast<std::uint64_t>(node_offset);
        if (!is_valid_guest_obj_ptr(m, ev, 0x98)) break;

        auto clear_if_dangling = [&](const char* stage) {
            const GuestAddr root = m.read<GuestAddr>(ev + 0x58ull);
            if (root != 0 && !is_valid_xlink_container(m, root)) {
                const GuestAddr bad_vt = is_valid_guest_obj_ptr(m, root, 8) ? m.read<GuestAddr>(root) : 0ull;
                m.write<GuestAddr>(ev + 0x58ull, 0ull);
                if (guard_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                    log("VR XLink guard (%s): cleared dangling mRootContainer=0x%llx (vt=0x%llx) on Event=0x%llx",
                        stage, static_cast<unsigned long long>(root), static_cast<unsigned long long>(bad_vt),
                        static_cast<unsigned long long>(ev));
                }
            }
        };

        clear_if_dangling("pre");
        const std::uint32_t flags = m.read<std::uint32_t>(ev + 0x08ull);
        if ((flags & 0x50u) == 0x40u) {
            GuestContext tmp = c;
            tmp.x[0] = ev;
            tmp.x[1] = m.read<GuestAddr>(ev + 0x30ull);
            b.dispatcher->call(kXlinkEventReEmit, tmp);
            const std::uint32_t updated = m.read<std::uint32_t>(ev + 0x08ull);
            m.write<std::uint32_t>(ev + 0x08ull, updated & ~0x40u);
            clear_if_dangling("post-reEmit");
        }

        if (next_node == node) break;
        node = next_node;
    }
}

// Virtual xlink2::UserInstanceELink::calc (0x8acd678) & UserInstanceSLink::calc (0x8acfd7c):
// Every mutator in XLink2 (UserInstance::sleep f_8ad9a48, destroy f_8ad97d0, killAll f_8ad9b74, emit,
// Event::kill/fade/fadeBySystem) acquires System::getLock() (a recursive sead::SpinLock, f_8c70298/f_8c702f8),
// whereas UserInstanceELink/SLink::calc iterate mEventList and call Event::calc (f_8ad2d98) unlocked.
// On multi-core PC hosts without Switch thread priority pinning, end-of-match actor teardown (sleep/freeAllEvent,
// which frees mRootContainer to UnitHeap without nulling Event+0x58) races with ActorParallelCalc workers,
// causing Event::calc at 0x8ad2df4 to jump to 0xbf80000000000000 (-1.0f from a freed AssetContainer).
void hook_xlink_user_calc_impl(GuestContext& c, GuestMemory& m, GuestAddr orig_fn) {
    VrBridge& b = *g_bridge;
    const GuestAddr self = c.x[0];
    if (!is_valid_guest_obj_ptr(m, self, 0xd8)) {
        b.dispatcher->call_original(orig_fn, c);
        return;
    }

    GuestAddr sys = 0;
    GuestAddr lock_obj = 0;
    GuestAddr unlock_fn = 0;
    const GuestAddr user = m.read<GuestAddr>(self + 0x30ull);
    if (is_valid_guest_obj_ptr(m, user, 0x20)) {
        GuestContext tmp = c;
        tmp.x[0] = user;
        b.dispatcher->call(kXlinkUserGetSystem, tmp);
        sys = tmp.x[0];
        if (is_valid_guest_obj_ptr(m, sys, 0x78)) {
            const GuestAddr sys_vt = m.read<GuestAddr>(sys);
            if (is_valid_vtable_ptr(m, sys_vt) && m.contains(sys_vt + 0x40, 8)) {
                const GuestAddr get_lock_fn = m.read<GuestAddr>(sys_vt + 0x40ull);
                if (is_valid_guest_code_ptr(get_lock_fn)) {
                    GuestContext gl = c;
                    gl.x[0] = sys;
                    b.dispatcher->call(get_lock_fn, gl);
                    const GuestAddr cand_lock = gl.x[0];
                    if (is_valid_guest_obj_ptr(m, cand_lock, 8)) {
                        const GuestAddr lock_vt = m.read<GuestAddr>(cand_lock);
                        if (is_valid_vtable_ptr(m, lock_vt) && m.contains(lock_vt + 0x18, 8)) {
                            const GuestAddr lock_fn = m.read<GuestAddr>(lock_vt + 0x10ull);
                            const GuestAddr unlk_fn = m.read<GuestAddr>(lock_vt + 0x18ull);
                            if (is_valid_guest_code_ptr(lock_fn) && is_valid_guest_code_ptr(unlk_fn)) {
                                GuestContext lk = c;
                                lk.x[0] = cand_lock;
                                b.dispatcher->call(lock_fn, lk);
                                lock_obj = cand_lock;
                                unlock_fn = unlk_fn;
                            }
                        }
                    }
                }
            }
        }
    }

    const GuestContext unlock_base_ctx = c;
    auto unlock_guard = [&]() {
        if (lock_obj && unlock_fn) {
            GuestContext unlk = unlock_base_ctx;
            unlk.x[0] = lock_obj;
            b.dispatcher->call(unlock_fn, unlk);
        }
    };

    // Re-verify active & non-sleeping flags now that System::getLock() is held: UserInstance::sleep
    // (f_8ad9a48) may have just cleared mEventList under this lock before setting bit 1 on self+0xd0.
    if ((m.read<std::uint8_t>(self + 0xd0ull) & 0x02u) != 0u ||
        (sys && m.read<std::uint8_t>(sys + 0x74ull) == 0u)) {
        unlock_guard();
        return;
    }

    sanitize_xlink_user_events(b, c, m, self);
    b.dispatcher->call_original(orig_fn, c);
    unlock_guard();
}

void hook_xlink_user_elink_calc(GuestContext& c, GuestMemory& m) {
    hook_xlink_user_calc_impl(c, m, kXlinkUserInstanceELinkCalc);
}

void hook_xlink_user_slink_calc(GuestContext& c, GuestMemory& m) {
    hook_xlink_user_calc_impl(c, m, kXlinkUserInstanceSLinkCalc);
}

GuestAddr player_source(VrBridge& b, const GuestContext& c) {
    if (!b.player_source) {
        GuestContext tmp = c;
        tmp.x[0] = b.player_index;
        b.dispatcher->call(from_ghidra(game::InputSource_getByIndex), tmp);
        b.player_source = tmp.x[0];
    }
    return b.player_source;
}

// Virtual PlayerInput::updateControlType (0x82f1de8): keeps P1 locked in ARMS Thumbs-Up Motion
// (controlType = 2) when running in --vr so MotionCalib never drops to Joy-Con Grip gamepad mode (4).
void hook_player_input_control_update(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    const GuestAddr self = c.x[0];
    if (!b.xr || !b.xr->is_openxr() || !self || !m.contains(self + 0x118, 0x38)) {
        b.dispatcher->call_original(from_ghidra(game::PlayerInput_updateControlType), c);
        return;
    }

    const GuestAddr src = m.read<GuestAddr>(self + 0x128);
    const GuestAddr p0 = player_source(b, c);
    const bool is_p0 = (src != 0) && (p0 == 0 || src == p0);
    if (!is_p0) {
        b.dispatcher->call_original(from_ghidra(game::PlayerInput_updateControlType), c);
        return;
    }

    const GuestAddr calib = m.read<GuestAddr>(self + 0x140);
    if (calib && m.contains(calib + 0x9a8, 0xd0)) {
        m.write<std::uint8_t>(calib + 0x9a8, 0u);   // isGripMode = false
        m.write<std::uint32_t>(calib + 0xa70, 20u); // keep held-still counter reset
    }

    b.dispatcher->call_original(from_ghidra(game::PlayerInput_updateControlType), c);

    std::uint8_t grip_flag = 0;
    if (calib && m.contains(calib + 0x9a8, 1)) {
        grip_flag = m.read<std::uint8_t>(calib + 0x9a8);
        if (grip_flag != 0) {
            m.write<std::uint8_t>(calib + 0x9a8, 0u);
            grip_flag = 0;
        }
    }

    std::uint8_t pad_style = 0xFFu;
    if (m.contains(src + 0xc28, 8)) {
        const GuestAddr ppad = m.read<GuestAddr>(src + 0xc28);
        if (ppad && m.contains(ppad + 0x19d, 1)) pad_style = m.read<std::uint8_t>(ppad + 0x19d);
    }

    std::uint32_t ctrl_type = m.read<std::uint32_t>(self + 0x118);
    if (pad_style == 2u && ctrl_type == 4u) {
        // JoyDual is connected but ARMS slipped into Joy-Con Grip button mode: restore Thumbs-Up Motion (2)
        // and clear the button-mode bits (0x6) in PlayerInput::mFlags (+0x130).
        m.write<std::uint32_t>(self + 0x118, 2u);
        if (m.contains(self + 0x130, 2)) {
            const std::uint16_t flags = m.read<std::uint16_t>(self + 0x130);
            m.write<std::uint16_t>(self + 0x130, static_cast<std::uint16_t>(flags & ~0x6u));
        }
        ctrl_type = 2u;
    }

    static std::uint32_t last_ctrl_type = ~0u;
    static std::uint8_t last_pad_style = 0xFFu;
    if (ctrl_type != last_ctrl_type || pad_style != last_pad_style) {
        log("VR PlayerInput: controlType %u -> %u (padStyle=%u [2=JoyDual], gripFlag=%u)", last_ctrl_type, ctrl_type,
            static_cast<unsigned>(pad_style), static_cast<unsigned>(grip_flag));
        last_ctrl_type = ctrl_type;
        last_pad_style = pad_style;
    }
}

// Virtual InputSource_update (0x8b455ac): lets native HandMotionPad -> InputSource run with our
// SixAxisSensorStates history, and fallback-injects via InputSource_injectPadAndMotion if minCount == 0.
void hook_input_source_update(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    const GuestContext saved = c;
    b.dispatcher->call_original(from_ghidra(game::InputSource_update), c);

    const bool is_p0 = (saved.x[0] == player_source(b, saved));
    if (is_p0 && b.xr && b.xr->is_openxr()) {
        XrFrame cur{};
        MotionSample sample{};
        bool have_motion = false;
        {
            std::lock_guard<std::mutex> lk(b.frame_mu);
            cur = b.frame;
            sample = b.cached_motion;
            have_motion = b.has_cached_motion;
        }
        const std::int32_t min_cnt =
            m.contains(saved.x[0] + 0x150, 4) ? m.read<std::int32_t>(saved.x[0] + 0x150) : 0;

        if (min_cnt > 0) {
            static bool logged_native_motion = false;
            if (!logged_native_motion && m.contains(saved.x[0] + 0x15c, 0x68)) {
                logged_native_motion = true;
                log("VR InputSource: active via HandMotionPad (minCount=%d, acc0=(%.2f,%.2f,%.2f), acc1=(%.2f,%.2f,%.2f), dir0_12=%.2f, dir1_12=%.2f)",
                    min_cnt, m.read<float>(saved.x[0] + 0x15c), m.read<float>(saved.x[0] + 0x160),
                    m.read<float>(saved.x[0] + 0x164), m.read<float>(saved.x[0] + 0x168),
                    m.read<float>(saved.x[0] + 0x16c), m.read<float>(saved.x[0] + 0x170),
                    m.read<float>(saved.x[0] + 0x18c), m.read<float>(saved.x[0] + 0x1bc));
            }
        } else if (have_motion && cur.session_running) {
            // Fallback when HandMotionPad hasn't produced new samples yet on this tick.
            const bool in_fp = (b.view_mode.load(std::memory_order_relaxed) == VrViewMode::FirstPerson6Dof);
            const bool guard_l3 = in_fp && cur.hand[0].btn_thumb;
            PadState pad = pad_from_controllers(cur.hand, guard_l3);
            if (!guard_l3 && m.contains(saved.x[0] + 0x10, 0x90)) {
                std::memcpy(&pad, m.host(saved.x[0] + 0x10), 0x90);
            }
            m.write(b.scratch + kPad, pad);
            m.write(b.scratch + kMotion, sample);
            c = saved;
            c.x[1] = b.scratch + kPad;
            c.x[2] = b.scratch + kMotion;
            b.dispatcher->call(from_ghidra(game::InputSource_injectPadAndMotion), c);
            c = saved;  // InputSource_update returns void
        }
    }

    if (is_p0) {
        static GuestAddr main_src = 0;
        if (!main_src) {
            GuestContext tmp = saved;
            b.dispatcher->call(from_ghidra(0x00cb68b8), tmp);  // InputSource_getMain
            main_src = tmp.x[0];
        }
        if (main_src && main_src != saved.x[0]) {
            std::memcpy(m.host(main_src + 0x10), m.host(saved.x[0] + 0x10), 0xa0);
        }
    }
}

// Lp::Sys::GameFramework::procPresentDone_ (virtual, runs on Presentation Thread): invokes both
// nvnQueuePresentTexture and nvnWindowAcquireTexture. Signaling stereo completion AFTER call_original
// guarantees currentIndex is updated before the main thread begins recording Eye 1.
void hook_proc_present_done(GuestContext& c, GuestMemory&) {
    VrBridge& b = *g_bridge;
    b.dispatcher->call_original(kLpGameFrameworkProcPresentDone, c);
    b.signal_stereo_present_done();
}

// Lp::Sys::GameFramework::procFrame_ (virtual).
void hook_proc_frame(GuestContext& c, GuestMemory&) {
    VrBridge& b = *g_bridge;
    b.dispatcher->call_original(kLpGameFrameworkProcFrame, c);
}

// Virtual Sys::GfxMgr::draw (guest 0x8a6e270): invoked inside sead::GameFrameworkNx::procDraw_.
// In FirstPerson6Dof stereo mode, drains procCalc_ worker threads once (Eye 0), then synchronously re-records
// Display0's native mDrawMode == 1 DisplayLists for each eye (Eye 0 and Eye 1) right before Sys::GfxMgr::draw
// replays them into NVN. GPU-to-GPU barriers + per-submit UBO snapshotting in nvn_core eliminate wait_gpu_idle().
void hook_gfx_mgr_draw(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    const GuestAddr gfx_mgr = c.x[0];
    static const int test_mode = env_int("ARMSVR_TEST_RERECORD", 0);

    if (b.xr && b.xr->is_openxr() && b.stereo_pass_active &&
        b.view_mode.load(std::memory_order_relaxed) == VrViewMode::FirstPerson6Dof && b.has_fp_anchor &&
        b.stereo_rendered_frame.valid) {
        NativeDisplayTargets dl_tgt{};
        if (resolve_native_display_targets(m, gfx_mgr, dl_tgt) &&
            display0_has_active_3d_match_layer(b, m, dl_tgt.display0)) {
            if (!b.stereo_workers_drained) {
                const bool did_drain = (b.last_drained_proc_calc_seq != b.proc_calc_seq);
                if (did_drain) {
                    drain_proc_calc_workers_once(b, c, m, dl_tgt.gfx_mgr);
                    b.last_drained_proc_calc_seq = b.proc_calc_seq;
                }
                b.stereo_workers_drained = true;
                // Re-verify Display0 targets & active 3D match layer only when workers actually drained.
                if (did_drain && (!resolve_native_display_targets(m, gfx_mgr, dl_tgt) ||
                                  !display0_has_active_3d_match_layer(b, m, dl_tgt.display0))) {
                    b.stereo_active_display0.store(0, std::memory_order_release);
                    if (resolve_native_display_targets(m, gfx_mgr, dl_tgt) &&
                        m.read<std::uint32_t>(dl_tgt.display0 + 0xfc8) == 0u) {
                        (void)rerecord_display0_sync(b, c, m, dl_tgt);
                        const std::uint32_t gm_flags = m.read<std::uint32_t>(dl_tgt.gfx_mgr + 0x554);
                        m.write<std::uint32_t>(dl_tgt.gfx_mgr + 0x554, gm_flags | 0xc0u);
                    }
                    b.dispatcher->call_original(kGfxMgrDraw, c);
                    return;
                }
            }
            b.stereo_active_display0.store(dl_tgt.display0, std::memory_order_release);

            const int e = std::clamp(b.eye, 0, 1);
            nvn::set_vr_layer_record_kind(0);
            Mat34 cached_eye_view{};
            PerspectiveParams cached_eye_pp{};
            apply_eye_to_render_camera(b, c, m, b.stereo_rendered_frame.eye_pose[e],
                                       b.stereo_rendered_frame.eye_fov[e], b.fp_orig_near, b.fp_orig_far,
                                       &cached_eye_view, &cached_eye_pp);
            b.stereo_cached_eye_view = cached_eye_view;
            b.stereo_cached_eye_pp = cached_eye_pp;
            b.stereo_cached_cam_eye = e;
            b.stereo_applied_vcd_eye = -1;
            b.stereo_applied_view_entry = 0;
            if (e == 1) {
                const bool has_vcd = b.stereo_has_saved_vcd;
                const GuestAddr vcd_addr = b.stereo_view_cam_data;
                const GuestAddr ve_addr = b.stereo_view_entry;
                if (has_vcd && is_valid_guest_obj_ptr(m, vcd_addr, kViewCameraDataBytes) &&
                    is_valid_guest_obj_ptr(m, ve_addr, 0x3e8)) {
                    write_view_camera_data_matrices(b, c, m, vcd_addr, cached_eye_view, cached_eye_pp);
                    force_dirty_view_entry_ubo(m, ve_addr);
                }
            }
            std::uint32_t dl_count = 0;
            bool rec_ok = false;
            {
                ScopedStereoRerecord rerecord_guard(b);
                rec_ok = rerecord_display0_sync(b, c, m, dl_tgt, &dl_count);
            }
            // Mark bits 6 & 7 so f_8a6e270 skips re-running f_8a6f794 and immediately replays our fresh DisplayLists.
            const std::uint32_t gm_flags = m.read<std::uint32_t>(dl_tgt.gfx_mgr + 0x554);
            m.write<std::uint32_t>(dl_tgt.gfx_mgr + 0x554, gm_flags | 0xc0u);

            static std::uint32_t logged_dl_eyes = 0;
            if (!(logged_dl_eyes & (1u << e))) {
                logged_dl_eyes |= (1u << e);
                log("VR stereo DL: native mDrawMode=1 sync re-record eye=%d ok=%d dlCount=%u gfxMgr=0x%llx", e,
                    rec_ok ? 1 : 0, dl_count, static_cast<unsigned long long>(gfx_mgr));
            }
        } else if (b.stereo_active_display0.exchange(0, std::memory_order_acq_rel) != 0 &&
                   resolve_native_display_targets(m, gfx_mgr, dl_tgt) &&
                   m.read<std::uint32_t>(dl_tgt.display0 + 0xfc8) == 0u) {
            drain_proc_calc_workers_once(b, c, m, dl_tgt.gfx_mgr);
            (void)rerecord_display0_sync(b, c, m, dl_tgt);
            const std::uint32_t gm_flags = m.read<std::uint32_t>(dl_tgt.gfx_mgr + 0x554);
            m.write<std::uint32_t>(dl_tgt.gfx_mgr + 0x554, gm_flags | 0xc0u);
        }
        b.dispatcher->call_original(kGfxMgrDraw, c);
        return;
    }

    // If transitioning out of FirstPerson6Dof while procCalc_ workers skipped Display0 on this tick,
    // record Display0 synchronously once so the Cinema2D frame is never blank.
    if (b.stereo_active_display0.exchange(0, std::memory_order_acq_rel) != 0) {
        NativeDisplayTargets dl_tgt{};
        if (resolve_native_display_targets(m, gfx_mgr, dl_tgt)) {
            drain_proc_calc_workers_once(b, c, m, dl_tgt.gfx_mgr);
            if (m.read<std::uint32_t>(dl_tgt.display0 + 0xfc8) == 0u) {
                (void)rerecord_display0_sync(b, c, m, dl_tgt);
                const std::uint32_t gm_flags = m.read<std::uint32_t>(dl_tgt.gfx_mgr + 0x554);
                m.write<std::uint32_t>(dl_tgt.gfx_mgr + 0x554, gm_flags | 0xc0u);
            }
        }
    }

    // Desktop-only self-test hook (ARMSVR_TEST_RERECORD=1): exercises the exact native mDrawMode=1
    // zero-wait_gpu_idle dual synchronous DisplayList re-record + UBO-snapshot path for validation testing.
    if (test_mode == 1 && (!b.xr || !b.xr->is_openxr())) {
        NativeDisplayTargets dl_tgt{};
        if (resolve_native_display_targets(m, gfx_mgr, dl_tgt)) {
            nvn::set_vr_stereo_ubo_snapshot(true);
            drain_proc_calc_workers_once(b, c, m, dl_tgt.gfx_mgr);
            std::uint32_t dl0 = 0, dl1 = 0;
            (void)rerecord_display0_sync(b, c, m, dl_tgt, &dl0);
            (void)rerecord_display0_sync(b, c, m, dl_tgt, &dl1);
            const std::uint32_t gm_flags = m.read<std::uint32_t>(dl_tgt.gfx_mgr + 0x554);
            m.write<std::uint32_t>(dl_tgt.gfx_mgr + 0x554, gm_flags | 0xc0u);
            static std::uint32_t test_frames = 0;
            ++test_frames;
            if (test_frames == 1u || test_frames == 250u || test_frames == 500u) {
                log("VR test: ARMSVR_TEST_RERECORD frame=%u native mDrawMode=1 async dual-rerecord ok (dl0=%u, dl1=%u)",
                    test_frames, dl0, dl1);
            }
        }
    }

    b.dispatcher->call_original(kGfxMgrDraw, c);
}

// Invokes original Lp::Sys::GameFramework::procDraw_ while tracking whether sead::GameFrameworkNx::procDraw_
// actually queued a present to Presentation Thread (so Cinema2D -> FirstPerson6Dof transitions can drain
// in-flight presents accurately without ever mis-counting skipped frames).
bool invoke_proc_draw_tracked(VrBridge& b, GuestContext& c, GuestMemory& m) {
    const GuestAddr gf = c.x[0];
    const bool valid_gf = is_valid_guest_obj_ptr(m, gf, 0x218);
    const bool present_enabled =
        valid_gf && ((m.read<std::uint8_t>(gf + 0x212) & 3u) != 2u) && (m.read<std::uint8_t>(gf + 0x213) != 0u);
    const std::uint64_t handle_before = valid_gf ? m.read<std::uint64_t>(gf + 0x1d8) : 0ull;
    if (present_enabled) b.note_proc_draw_begin();
    b.dispatcher->call_original(kLpGameFrameworkProcDraw, c);
    if (!present_enabled) return false;
    const std::uint64_t handle_after = m.read<std::uint64_t>(gf + 0x1d8);
    if (handle_after == handle_before) {
        b.note_proc_draw_skipped();
        return false;
    }
    return true;
}

// Lp::Sys::GameFramework::procDraw_ (virtual): in Cinema2D/desktop renders a single pass; in
// FirstPerson6Dof match mode drains any prior in-flight Cinema2D present and GPU work, then drives a
// strictly serialized Eye 0 + Eye 1 dual-pass with Presentation Thread (keeping 100% of OpenXR API calls
// on Presentation Thread).
void hook_proc_draw(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;

    // Instant transition FirstPerson6Dof -> Cinema2D as soon as ARMS opens the in-match Pause Menu
    // (Lp::Sys::PauseMgr bit 3 = PollPausePage), with zero frame debounce.
    if (b.view_mode == VrViewMode::FirstPerson6Dof && is_game_pause_menu_active(m)) {
        log("VR mode: FirstPerson6Dof -> Cinema2D (pause menu)");
        if (b.xr) b.xr->recenter_cinema_quad();
        clear_fp_camera_targets(b);
    }

    // Fast fallback revert to Cinema2D (~133 ms at 90 Hz) if both CameraController::calc_ AND the match
    // 3D GfxLayer stop rendering (e.g. quitting from Pause Menu to loading screen / main menu). Tutorial
    // banners that pause CameraController::calc_ while keeping the 3D scene active reset frames_since_cam_calc.
    if (b.view_mode == VrViewMode::FirstPerson6Dof && ++b.frames_since_cam_calc > 12u) {
        log("VR mode: FirstPerson6Dof -> Cinema2D (camera inactive)");
        if (b.xr) b.xr->recenter_cinema_quad();
        clear_fp_camera_targets(b);
    }

    if (b.xr && b.xr->is_openxr() && b.view_mode == VrViewMode::FirstPerson6Dof && b.has_fp_anchor &&
        b.xr->is_session_running() && !b.xr->exit_requested()) {
        const XrFrame cur = b.snapshot_vr_frame();
        if (cur.valid) {
            auto wait_sliced = [&](auto&& wait_fn, const char* label) -> bool {
                constexpr int kTotalMs = 5000;
                constexpr int kSliceMs = 250;
                for (int waited = 0; waited < kTotalMs; waited += kSliceMs) {
                    if (b.xr->exit_requested()) return false;
                    if (wait_fn(kSliceMs)) return true;
                }
                log("VR stereo WARN: timed out waiting for %s after %d ms", label, kTotalMs);
                return false;
            };

            // 1. Drain any prior in-flight Cinema2D or pipelined Eye 1 present on Presentation Thread BEFORE
            // starting Frame N Eye 0 (overlaps Frame N-1 Eye 1 xrEndFrame + mirror with Frame N procCalc_!).
            const bool prior_drained = wait_sliced(
                [&](int ms) { return b.wait_prior_presents_drained(ms); }, "prior present drain");
            if (!prior_drained || b.xr->exit_requested()) {
                b.stereo_pass_active = false;
                b.stereo_rerecording.store(false, std::memory_order_release);
                b.stereo_active_display0.store(0, std::memory_order_release);
                b.stereo_workers_drained = false;
                b.eye = 0;
                clear_stereo_frame_state(b);
                (void)invoke_proc_draw_tracked(b, c, m);
                return;
            }

            const GuestAddr snap = b.active_snapshot_addr;
            const GuestAddr lookat = b.active_lookat_addr;
            const GuestAddr proj = b.active_proj_addr;
            const bool have_snap = is_valid_guest_obj_ptr(m, snap, kCameraSnapshotBytes);
            const bool have_lookat = is_valid_guest_obj_ptr(m, lookat, kLookAtCameraBytes);
            const bool have_proj = is_valid_guest_obj_ptr(m, proj, kPerspectiveProjBytes);
            std::array<std::uint8_t, kCameraSnapshotBytes> saved_snap{};
            std::array<std::uint8_t, kLookAtCameraBytes> saved_lookat{};
            std::array<std::uint8_t, kPerspectiveProjBytes> saved_proj{};
            if (have_snap) std::memcpy(saved_snap.data(), m.host(snap), kCameraSnapshotBytes);
            if (have_lookat) std::memcpy(saved_lookat.data(), m.host(lookat), kLookAtCameraBytes);
            if (have_proj) std::memcpy(saved_proj.data(), m.host(proj), kPerspectiveProjBytes);

            b.stereo_rendered_frame = cur;
            clear_stereo_frame_state(b);
            b.stereo_workers_drained = false;
            b.stereo_rerecording.store(false, std::memory_order_release);
            b.stereo_pass_active = true;
            ScopedVrHudCapture hud_capture(true);

            // Execute Eye 0 and Eye 1 directly on `c` (saving/restoring `saved_c`) so `current_guest_context()`
            // reflects the live guest PC/LR/SP/registers if a fault ever occurs inside stereo rendering.
            const GuestContext saved_c = c;
            using Clock = std::chrono::steady_clock;

            // Eye 0 (left): hook_gfx_mgr_draw drains procCalc_ workers once, applies Eye 0 camera, synchronously
            // re-records Display0, and submits asynchronously to Vulkan (UBO snapshotting + GPU-to-GPU barriers).
            b.eye = 0;
            hud_capture.set_eye(0);
            nvn::set_vr_layer_record_kind(0);
            b.begin_stereo_eye0(cur);
            const auto t_e0_start = Clock::now();
            const bool eye0_submitted = invoke_proc_draw_tracked(b, c, m);
            const auto t_e0_end = Clock::now();
            nvn::set_vr_layer_record_kind(0);
            const bool eye0_ok =
                eye0_submitted && wait_sliced([&](int ms) { return b.wait_stereo_eye0_done(ms); }, "Eye 0 present");

            // Eye 1 (right) using the exact same HMD poses/FOVs: skips 2D UI layers and DepthShadow regeneration,
            // submitting asynchronously on the same VkQueue with zero wait_gpu_idle().
            std::uint64_t eye1_ns = 0;
            bool eye1_submitted = false;
            auto t_e1_end = t_e0_end;
            if (eye0_ok && !b.xr->exit_requested()) {
                b.eye = 1;
                hud_capture.set_eye(1);
                nvn::set_vr_layer_record_kind(0);
                b.begin_stereo_eye1();
                c = saved_c;
                const auto t_e1_start = Clock::now();
                eye1_submitted = invoke_proc_draw_tracked(b, c, m);
                t_e1_end = Clock::now();
                nvn::set_vr_layer_record_kind(0);
                eye1_ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t_e1_end - t_e1_start).count());
                if (!eye1_submitted) {
                    b.complete_stereo_eye1();
                }
                // Let Presentation Thread execute Eye 1 blit + xrEndFrame + desktop mirror concurrently with
                // Frame N+1's procCalc_; wait_prior_presents_drained() synchronizes cleanly at the next frame start.
            } else {
                // Reset stereo state on skip, timeout, or shutdown so Cinema2D/exit stays clean.
                b.complete_stereo_eye1();
            }
            c = saved_c;

            if (eye0_ok && eye1_submitted) {
                const std::uint64_t eye0_ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t_e0_end - t_e0_start).count());
                const std::int64_t now_ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t_e1_end.time_since_epoch()).count();
                std::uint64_t interval_ns = 0;
                if (b.last_stereo_frame_ns > 0) {
                    const std::int64_t dt = now_ns - b.last_stereo_frame_ns;
                    if (dt > 0 && dt < 500'000'000LL) interval_ns = static_cast<std::uint64_t>(dt);
                }
                b.last_stereo_frame_ns = now_ns;
                nvn::record_stereo_frame_timing(eye0_ns, eye1_ns, interval_ns);
            }

            {
                std::lock_guard<std::mutex> lk(b.stereo_state_mu);
                if (b.stereo_has_saved_vcd && is_valid_guest_obj_ptr(m, b.stereo_view_cam_data, kViewCameraDataBytes)) {
                    std::memcpy(m.host(b.stereo_view_cam_data), b.stereo_saved_vcd.data(), kViewCameraDataBytes);
                }
            }
            clear_stereo_frame_state(b);
            if (have_snap) std::memcpy(m.host(snap), saved_snap.data(), kCameraSnapshotBytes);
            if (have_lookat) std::memcpy(m.host(lookat), saved_lookat.data(), kLookAtCameraBytes);
            if (have_proj) std::memcpy(m.host(proj), saved_proj.data(), kPerspectiveProjBytes);
            b.stereo_rerecording.store(false, std::memory_order_release);
            b.stereo_pass_active = false;
            b.stereo_workers_drained = false;
            b.eye = 0;
            return;
        }
    }

    // If we just transitioned out of FirstPerson6Dof while a pipelined Eye 1 present is still finishing
    // on Presentation Thread, drain it before Cinema2D acquires/presents its next frame.
    if (b.current_stereo_phase() != StereoPhase::Inactive) {
        (void)b.wait_prior_presents_drained(5000);
    }
    b.stereo_rerecording.store(false, std::memory_order_release);
    b.stereo_pass_active = false;
    b.stereo_workers_drained = false;
    b.eye = 0;
    clear_stereo_frame_state(b);
    (void)invoke_proc_draw_tracked(b, c, m);
}

// Synchronizes ARMS's native dynamic resolution controller (f_80cf724, *(App::System + 0x228)) in --vr
// mode with host_vr_dynamic_res() via its built-in bit-4 (0x10) lock flag at res_mgr+0x44:
// - false (Locked): sets bit 0x10 so render targets & nvnWindowSetCrop stay locked at 1920x1080 logical.
// - true (Dynamic): clears bit 0x10 so ARMS scales internal resolution dynamically for 90 FPS headroom.
void sync_vr_dynamic_resolution(GuestMemory& m) {
    if (!m.contains(kAppSystemGot, 8)) return;
    const GuestAddr slot = m.read<GuestAddr>(kAppSystemGot);
    if (!is_valid_guest_obj_ptr(m, slot, 8)) return;
    const GuestAddr app_sys = m.read<GuestAddr>(slot);
    if (!is_valid_guest_obj_ptr(m, app_sys, 0x230)) return;
    const GuestAddr res_mgr = m.read<GuestAddr>(app_sys + 0x228ull);
    if (!is_valid_guest_obj_ptr(m, res_mgr, 0x50)) return;
    const bool allow_dynres = host_vr_dynamic_res();
    const std::uint32_t flags = m.read<std::uint32_t>(res_mgr + 0x44ull);
    const std::uint32_t want_flags = allow_dynres ? (flags & ~0x10u) : (flags | 0x10u);
    if (want_flags != flags) {
        m.write<std::uint32_t>(res_mgr + 0x44ull, want_flags);
        static int last_logged_mode = -1;
        const int mode = allow_dynres ? 1 : 0;
        if (last_logged_mode != mode) {
            last_logged_mode = mode;
            log("VR resolution: ARMS native dynamic resolution %s (res_mgr=0x%llx, flags 0x%x -> 0x%x)",
                allow_dynres ? "ENABLED (dynamic FPS stability)" : "LOCKED (1920x1080 logical)",
                static_cast<unsigned long long>(res_mgr), flags, want_flags);
        }
    }
}

// ARMS advances physics, animations, hitstop, and timers by a fixed 1/60 s step inside procCalc_ (no global dt).
// At 60 FPS pass straight through; at >60 FPS (90/120/144/240/Unlocked) or in VR mode gate procCalc_ to an
// exact 60 Hz cadence so presentation runs at full Quest HMD refresh rate while gameplay stays at real 1x speed.
void hook_proc_calc(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    if (b.xr && b.xr->is_openxr()) sync_vr_dynamic_resolution(m);
    if ((!b.xr || !b.xr->is_openxr()) && host_target_fps() == TargetFps::Fps60) {
        g_sim_gate.reset();
        ++b.proc_calc_seq;
        b.dispatcher->call_original(kLpGameFrameworkProcCalc, c);
        return;
    }
    const std::int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
    if (g_sim_gate.should_step(now_ns)) {
        ++b.proc_calc_seq;
        b.dispatcher->call_original(kLpGameFrameworkProcCalc, c);
    }
}

void hook_boot_calc(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    const std::uint64_t self = c.x[0];
    b.dispatcher->call_original(0x80514ccull, c);
    static std::uint32_t calls = 0;
    static std::int32_t last_state = -999;
    const std::int32_t state = m.read<std::int32_t>(self + 0x772c);
    const std::int32_t timer = m.read<std::int32_t>(self + 0x774c);
    const std::uint32_t elapsed = m.read<std::uint32_t>(self + 0x840);
    if (state != last_state || (calls % 300) == 0) {
        last_state = state;
        log("boot_calc[%u]: state=%d timer=%d elapsed=%u", calls, state, timer, elapsed);
    }
    ++calls;
}

void hook_ui_input_read(GuestContext& c, GuestMemory& m) {
    VrBridge& b = *g_bridge;
    const std::uint32_t w1 = static_cast<std::uint32_t>(c.x[1]);
    const std::int32_t mode = c.x[2] ? m.read<std::int32_t>(c.x[2]) : -99;
    const std::int32_t w3 = static_cast<std::int32_t>(c.x[3]);
    const std::uint64_t src = c.x[4];
    b.dispatcher->call_original(0x82edaecull, c);
    static std::uint32_t calls = 0;
    const std::uint32_t ret = static_cast<std::uint32_t>(c.x[0]);
    if (ret != 0 || calls < 20 || (calls % 500) == 0) {
        log("ui_input[%u]: w1=0x%x mode=%d idx=%d src=0x%llx -> ret=%u", calls, w1, mode, w3,
            static_cast<unsigned long long>(src), ret);
    }
    ++calls;
}

}  // namespace

void VrBridge::publish_vr_frame(const XrFrame& polled, bool session_active) {
    MotionSample ms{};
    DesktopPadState pad{};
    HybridMotionState hms{};
    bool request_cinema_recenter = false;
    bool log_r3_recenter = false;
    {
        std::lock_guard<std::mutex> lk(frame_mu);
        frame = polled;
        if (session_active && polled.session_running) {
            // Recenter VR pose & Cinema2D on Right Thumbstick Click (R3) held >= 0.40s (single-fire per hold).
            // L3 is exclusively reserved for Guard so there is zero conflict between Guard and Recenter.
            static float r3_hold_sec = 0.0f;
            static bool r3_fired = false;
            const float safe_dt = (polled.dt > 1e-4f && polled.dt < 0.25f) ? polled.dt : (1.0f / 90.0f);
            bool r3_recenter = false;
            if (polled.hand[1].btn_thumb) {
                r3_hold_sec += safe_dt;
                if (!r3_fired && r3_hold_sec >= 0.40f) {
                    r3_fired = true;
                    r3_recenter = true;
                }
            } else {
                r3_hold_sec = 0.0f;
                r3_fired = false;
            }
            if (polled.valid && (!has_seated_origin || r3_recenter)) {
                seated_origin = polled.head_pose.position;
                seated_yaw = pose_yaw_radians(polled.head_pose.orientation);
                has_seated_origin = true;
                if (r3_recenter) {
                    request_cinema_recenter = true;
                    log_r3_recenter = true;
                }
            }
            const float head_yaw = polled.valid ? pose_yaw_radians(polled.head_pose.orientation) : 0.0f;
            const bool in_fp = (view_mode.load(std::memory_order_relaxed) == VrViewMode::FirstPerson6Dof);
            motion.update_hybrid(polled.hand, polled.dt, head_yaw, ms, &hms, in_fp);
            cached_motion = ms;
            has_cached_motion = true;
            const ControllerStyle style = resolve_controller_style(host_controller_style(), true, false);
            const bool guard_active_fp = in_fp && hms.guard_active;
            pad = desktop_pad_from_controllers(polled.hand, style, guard_active_fp, in_fp);
        } else {
            has_cached_motion = false;
        }
    }
    if (log_r3_recenter) log("VR recenter: pose & Cinema2D recentered (R3 hold)");
    if (request_cinema_recenter && xr) xr->recenter_cinema_quad();
    if (session_active && polled.session_running) {
        static std::uint32_t punch_log_count = 0;
        for (int h = 0; h < 2; ++h) {
            if (hms.punch_triggered[h] && punch_log_count < 30u) {
                ++punch_log_count;
                log("VR punch[%u]: %s (%s) fwd_vel=%.2f m/s fwd_acc=%.1f m/s^2 accel=(%.2f,%.2f,%.2f)%s",
                    punch_log_count, h == 0 ? "LEFT" : "RIGHT", hms.punch_from_trigger[h] ? "trigger" : "motion",
                    hms.fwd_vel[h], hms.fwd_acc[h], ms.accel[h][0], ms.accel[h][1], ms.accel[h][2],
                    hms.grab_active ? " [GRAB]" : "");
            }
        }
        static bool logged_grab = false, logged_guard = false;
        if (!logged_grab && hms.grab_active) {
            logged_grab = true;
            log("VR motion: first Grab detected (accL=(%.2f,%.2f,%.2f), accR=(%.2f,%.2f,%.2f))",
                ms.accel[0][0], ms.accel[0][1], ms.accel[0][2], ms.accel[1][0], ms.accel[1][1], ms.accel[1][2]);
        }
        if (!logged_guard && hms.guard_active) {
            logged_guard = true;
            log("VR motion: first Guard detected!");
        }
    }
    nn_hid_set_vr_state(pad, ms.accel, ms.direction, ms.ang_vel, ms.angle,
                        session_active && polled.session_running);
}

XrFrame VrBridge::snapshot_vr_frame() {
    std::lock_guard<std::mutex> lk(frame_mu);
    return frame;
}

void VrBridge::note_proc_draw_begin() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    ++proc_draw_seq;
}

void VrBridge::note_proc_draw_skipped() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    if (proc_draw_seq > 0) --proc_draw_seq;
    stereo_cv.notify_all();
}

bool VrBridge::wait_prior_presents_drained(int timeout_ms) {
    std::unique_lock<std::mutex> lk(stereo_mu);
    const std::uint64_t target = proc_draw_seq;
    const bool done = stereo_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                         [&] { return present_done_seq >= target || stereo_aborted; });
    return done && !stereo_aborted && present_done_seq >= target;
}

void VrBridge::begin_stereo_eye0(const XrFrame& rendered_frame) {
    std::lock_guard<std::mutex> lk(stereo_mu);
    stereo_submit_frame = rendered_frame;
    stereo_eye0_done = false;
    stereo_eye1_done = false;
    stereo_phase = StereoPhase::Eye0Pending;
}

bool VrBridge::wait_stereo_eye0_done(int timeout_ms) {
    std::unique_lock<std::mutex> lk(stereo_mu);
    const bool done = stereo_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                         [&] { return stereo_eye0_done || stereo_aborted; });
    return done && stereo_eye0_done && !stereo_aborted;
}

void VrBridge::begin_stereo_eye1() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    stereo_eye1_done = false;
    stereo_phase = StereoPhase::Eye1Pending;
}

bool VrBridge::wait_stereo_eye1_done(int timeout_ms) {
    std::unique_lock<std::mutex> lk(stereo_mu);
    const bool done = stereo_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                         [&] { return stereo_eye1_done || stereo_aborted; });
    return done && stereo_eye1_done && !stereo_aborted;
}

StereoPhase VrBridge::current_stereo_phase() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    return stereo_phase;
}

XrFrame VrBridge::stereo_frame_for_submit() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    return stereo_submit_frame;
}

void VrBridge::mark_stereo_eye0_presented() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    if (stereo_phase == StereoPhase::Eye0Pending) stereo_phase = StereoPhase::Eye0Presented;
}

void VrBridge::mark_stereo_eye1_presented() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    if (stereo_phase == StereoPhase::Eye1Pending) stereo_phase = StereoPhase::Eye1Presented;
}

void VrBridge::signal_stereo_present_done() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    ++present_done_seq;
    if (stereo_phase == StereoPhase::Eye0Presented) {
        stereo_eye0_done = true;
    } else if (stereo_phase == StereoPhase::Eye1Presented) {
        stereo_phase = StereoPhase::Inactive;
        stereo_eye1_done = true;
    }
    stereo_cv.notify_all();
}

void VrBridge::complete_stereo_eye0() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    stereo_eye0_done = true;
    stereo_cv.notify_all();
}

void VrBridge::complete_stereo_eye1() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    stereo_phase = StereoPhase::Inactive;
    stereo_eye1_done = true;
    stereo_cv.notify_all();
}

void VrBridge::abort_stereo_wait() {
    std::lock_guard<std::mutex> lk(stereo_mu);
    stereo_aborted = true;
    stereo_phase = StereoPhase::Inactive;
    stereo_cv.notify_all();
}

void write_perspective(GuestMemory& m, GuestAddr proj, const PerspectiveParams& p) {
    const float half = p.fovy * 0.5f;
    const float fields[] = {p.near_z, p.far_z, p.fovy, std::sin(half), std::cos(half), std::tan(half),
                            p.aspect, p.off_x, p.off_y};
    for (int i = 0; i < 9; ++i) m.write<float>(proj + 0x98 + i * 4, fields[i]);
    m.write<std::uint8_t>(proj + 0x08, 1);  // Projection: matrix dirty
    m.write<std::uint8_t>(proj + 0x09, 1);  // device matrix dirty
}

void install_vr_hooks(Dispatcher& d, VrBridge& bridge) {
    if (!d.memory().commit(kScratch, kScratchSize)) {
        log("cannot commit the VR scratch buffer");
        std::abort();
    }
    g_bridge = &bridge;
    bridge.dispatcher = &d;
    bridge.scratch = kScratch;
    bridge.fp_config = load_fp_config();
    bridge.world_scale = bridge.fp_config.world_scale;
    bridge.motion.set_mode(MotionMode::HybridQuest3);

    d.set_override(from_ghidra(game::CameraController_calc), hook_camera_controller_calc);
    d.set_override(from_ghidra(game::Layer_draw), hook_layer_draw);
    d.set_override(from_ghidra(game::Layer_postDraw), hook_layer_post_draw);
    d.set_override(kDisplayListJobInvoke, hook_display_list_job_invoke);
    d.set_override(from_ghidra(game::GfxLayer_drawStep), hook_gfx_layer_draw);
    d.set_override(kGfxLayer3DCustomStep, hook_gfx_layer_3d_custom_step);
    d.set_override(from_ghidra(game::UiTransitionPage_calc), hook_ui_transition_page_calc);
    d.set_override(kXlinkUserInstanceELinkCalc, hook_xlink_user_elink_calc);
    d.set_override(kXlinkUserInstanceSLinkCalc, hook_xlink_user_slink_calc);
    d.set_override(from_ghidra(game::PlayerInput_updateControlType), hook_player_input_control_update);
    d.set_override(from_ghidra(game::InputSource_update), hook_input_source_update);
    d.set_override(kLpGameFrameworkProcFrame, hook_proc_frame);
    d.set_override(kGfxMgrDraw, hook_gfx_mgr_draw);
    d.set_override(kLpGameFrameworkProcDraw, hook_proc_draw);
    d.set_override(kLpGameFrameworkProcPresentDone, hook_proc_present_done);
    d.set_override(kLpGameFrameworkProcCalc, hook_proc_calc);
    if (const char* e = std::getenv("ARMSVR_HID_LOG"); e && e[0] && e[0] != '0') {
        d.set_override(0x80514ccull, hook_boot_calc);
        d.set_override(0x82edaecull, hook_ui_input_read);
    }
}

}  // namespace armsvr

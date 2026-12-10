#pragma once
// nvn shim. The game imports only nvnBootstrapLoader; nvn_loadProcs (Ghidra 009dd5bc) then asks
// nvnDeviceGetProcAddress for 477 names and stores the pointers in its pp_nvn* cells.
// Each name gets an HLE thunk; implementations are filled in module by module on top of Vulkan
// (docs/architecture.md §3). Unimplemented procs log once and return 0.
#include <span>

#include "runtime/hle.h"

namespace armsvr {

struct NvnProcInfo {
    const char* name;
    GuestAddr ghidra_cell;  // pp_<name> cell in the Ghidra project (for cross-reference only)
};

std::span<const NvnProcInfo> nvn_procs();  // generated list, in the order the game resolves them
void register_nvn(HleTable& t);            // also registers nv:: and nn::vi
void register_nv_vi(HleTable& t);
void register_nvn_state(HleTable& t);  // state objects, programs, device/queue/event odds and ends
void register_nvn_core(HleTable& t);  // queue, memory pool, buffer, texture, window, sync, command buffer

namespace nvn {
// Captures the currently acquired primary window texture for the given VR eye after waiting for queued GPU work.
bool capture_primary_window_vr_eye(int eye);
// Enables/disables transparent offscreen 2D VR HUD capture for FirstPerson6Dof stereo rendering:
// on Eye 0, 2D UI layers targeting the window texture render into a dedicated RGBA8 HUD surface (with
// Porter-Duff OVER alpha) for submission as a floating OpenXR Quad layer at comfortable distance;
// on Eye 1, 2D UI draws targeting the window texture are skipped so both stereo eyes stay pure 3D.
void set_vr_hud_capture_mode(bool enabled, int eye = 0);
// Tags recorded NVN commands with the current agl::lyr::Layer kind: 0 = unspecified, 1 = 3D GfxLayer, 2 = 2D UI Layer.
void set_vr_layer_record_kind(std::uint8_t kind);
// Sets an explicit VR internal NVN resolution scale in quarter-steps (0 = use desktop setting,
// 4 = 1.0x, 5 = 1.25x [2400x1350], 6 = 1.5x [2880x1620], 8 = 2.0x [3840x2160]).
void set_vr_res_scale_q(std::uint32_t scale_q);
// Enables/disables per-submit host-imported UBO snapshotting into the active frame's UBO ring so
// stereo eye passes can overlap asynchronously on the GPU without calling wait_gpu_idle().
void set_vr_stereo_ubo_snapshot(bool enabled);
// Waits for all queued Vulkan GPU work to complete and retires completed frame slots before in-place Guest RAM reuse.
void wait_gpu_idle();
// Records elapsed nanoseconds spent inside OpenXR xrWaitFrame for the periodic 60-frame timing log.
void record_xr_wait_ns(std::uint64_t ns);
// Records per-eye durations and wall-clock stereo frame interval for real stereoFPS telemetry.
void record_stereo_frame_timing(std::uint64_t eye0_ns, std::uint64_t eye1_ns, std::uint64_t stereo_interval_ns);
}  // namespace nvn

}  // namespace armsvr

// nn::hid: desktop input (Win32 keyboard + optional XInput gamepad) exposed as Pro Controller (FullKey)
// by default, or Handheld/JoyDual via ARMSVR_HID_STYLE.
// VR motion does not go through here: vr/game_hooks.cpp injects it into the game's InputSource
// (InputSource_injectPadAndMotion), after the game has processed this state.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>
#include <unordered_set>

#include "core/guest.h"
#include "runtime/desktop_input.h"
#include "runtime/guest_layout.h"
#include "runtime/hle.h"

namespace armsvr {
namespace {

constexpr std::uint32_t kStyleFullKey = 1u << 0;
constexpr std::uint32_t kStyleHandheld = 1u << 1;
constexpr std::uint32_t kStyleJoyDual = 1u << 2;
constexpr std::uint32_t kNpadIdNo1 = 0u;
constexpr std::uint32_t kNpadIdHandheld = 0x20u;
constexpr std::uint64_t kNpadStateSize = 0x28;     // NpadFullKeyState / Handheld / JoyDual / Left / Right
constexpr std::uint64_t kSixAxisStateSize = 0x60;  // SixAxisSensorState

struct VrSixAxisSample {
    float accel[3] = {0.f, 0.f, -1.f};
    float dir[3][4] = {{1, 0, 0, 0}, {0, 0, 1, 0}, {0, -1, 0, 0}};
    float ang_vel[3] = {};
    float angle[3] = {};
};

constexpr std::size_t kVrSixAxisRingSize = 32;
constexpr std::size_t kVrSixAxisRingMask = kVrSixAxisRingSize - 1u;

std::atomic<bool> g_vr_hid_active{false};
struct VrHidSnapshot {
    std::mutex mu;
    bool valid = false;
    DesktopPadState pad{};
    VrSixAxisSample ring[2][kVrSixAxisRingSize]{};
    VrSixAxisSample prev[2]{};
    std::uint64_t sixaxis_seq = kVrSixAxisRingSize;
    std::uint64_t last_delivered_seq[2] = {kVrSixAxisRingSize, kVrSixAxisRingSize};
    std::chrono::steady_clock::time_point last_push_tp{};
    bool has_push_tp = false;
    double sub_sample_accum = 0.0;
} g_vr_hid;

VrSixAxisSample lerp_sixaxis(const VrSixAxisSample& a, const VrSixAxisSample& b, float t) {
    VrSixAxisSample out{};
    const float omt = 1.0f - t;
    for (int i = 0; i < 3; ++i) {
        out.accel[i] = a.accel[i] * omt + b.accel[i] * t;
        out.ang_vel[i] = a.ang_vel[i] * omt + b.ang_vel[i] * t;
        out.angle[i] = a.angle[i] * omt + b.angle[i] * t;
        for (int j = 0; j < 4; ++j) out.dir[i][j] = a.dir[i][j] * omt + b.dir[i][j] * t;
    }
    return out;
}

std::uint32_t active_style() {
    static const std::uint32_t env_override = [] {
        const char* env = std::getenv("ARMSVR_HID_STYLE");
        if (!env || !env[0]) return 0u;
        const std::string_view v{env};
        if (v == "handheld") return kStyleHandheld;
        if (v == "joydual") return kStyleJoyDual;
        if (v == "fullkey") return kStyleFullKey;
        return 0u;
    }();
    if (env_override != 0u) return env_override;
    return g_vr_hid_active.load(std::memory_order_relaxed) ? kStyleJoyDual : kStyleFullKey;
}
std::uint32_t active_npad_id() { return active_style() == kStyleHandheld ? kNpadIdHandheld : kNpadIdNo1; }
std::uint32_t attributes_for(std::uint32_t style) {
    if (style == kStyleFullKey) return 0x3u;   // IsConnected | IsWired
    if (style == kStyleJoyDual) return 0x15u;  // IsConnected | IsLeftConnected | IsRightConnected
    return 0x1u;                               // IsConnected
}

DesktopPadState g_history[16]{};
std::uint64_t g_sampling = 16;

void nop(GuestContext&, GuestMemory&) {}

bool hid_log_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("ARMSVR_HID_LOG");
        return e && e[0] && e[0] != '0';
    }();
    return on;
}

void get_npad_style_set(GuestContext& c, GuestMemory& m) {  // (const uint32& id) -> BitFlagSet<32>
    const std::uint32_t id = m.contains(c.x[0], 4) ? m.read<std::uint32_t>(c.x[0]) : ~0u;
    const std::uint32_t style = (id == active_npad_id()) ? active_style() : 0;
    if (hid_log_enabled()) {
        static std::uint32_t logged_mask = 0;
        const std::uint32_t bit = (id < 32) ? (1u << id) : (id == kNpadIdHandheld ? (1u << 31) : 0u);
        if (bit && !(logged_mask & bit)) {
            logged_mask |= bit;
            log("hid: GetNpadStyleSet(id=0x%x) -> 0x%x", id, style);
        }
    }
    c.x[0] = style;
}

template <std::uint32_t Style>
void get_npad_states_for(GuestContext& c, GuestMemory& m) {  // (State* out, int count, const uint32& id) -> int
    const GuestAddr out = c.x[0];
    const std::uint64_t n = std::min<std::uint64_t>(static_cast<std::uint32_t>(c.x[1]), 16);
    const std::uint32_t id = m.contains(c.x[2], 4) ? m.read<std::uint32_t>(c.x[2]) : ~0u;
    if (!n || !m.contains(out, n * kNpadStateSize)) {
        c.x[0] = 0;
        return;
    }
    if (Style != active_style() || id != active_npad_id()) {
        std::memset(m.host(out), 0, n * kNpadStateSize);
        c.x[0] = 0;
        return;
    }
    ++g_sampling;
    DesktopPadState cur = desktop_input_poll();
    if (g_vr_hid_active.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lk(g_vr_hid.mu);
        if (g_vr_hid.valid) {
            cur.buttons |= g_vr_hid.pad.buttons;
            cur.lx = std::clamp(cur.lx + g_vr_hid.pad.lx, -hid::kStickMax, hid::kStickMax);
            cur.ly = std::clamp(cur.ly + g_vr_hid.pad.ly, -hid::kStickMax, hid::kStickMax);
            cur.rx = std::clamp(cur.rx + g_vr_hid.pad.rx, -hid::kStickMax, hid::kStickMax);
            cur.ry = std::clamp(cur.ry + g_vr_hid.pad.ry, -hid::kStickMax, hid::kStickMax);
            static bool logged_vr_hid = false;
            if (!logged_vr_hid && (g_vr_hid.pad.buttons != 0 || std::abs(g_vr_hid.pad.lx) > 8000 ||
                                   std::abs(g_vr_hid.pad.ly) > 8000)) {
                logged_vr_hid = true;
                log("hid: VR Touch input delivered to GetNpadStates<0x%x> (btn=0x%llx L=(%d,%d))", Style,
                    static_cast<unsigned long long>(g_vr_hid.pad.buttons), g_vr_hid.pad.lx, g_vr_hid.pad.ly);
            }
        }
    }
    g_history[g_sampling & 15] = cur;
    if (hid_log_enabled()) {
        static std::uint64_t prev_btn = ~0ull;
        static std::int32_t prev_lx = 0, prev_ly = 0;
        if (cur.buttons != prev_btn || std::abs(cur.lx - prev_lx) > 2000 || std::abs(cur.ly - prev_ly) > 2000) {
            prev_btn = cur.buttons;
            prev_lx = cur.lx;
            prev_ly = cur.ly;
            log("hid: GetNpadStates<0x%x>(id=0x%x, n=%llu) sample=%llu btn=0x%llx L=(%d,%d) R=(%d,%d)",
                Style, id, static_cast<unsigned long long>(n), static_cast<unsigned long long>(g_sampling),
                static_cast<unsigned long long>(cur.buttons), cur.lx, cur.ly, cur.rx, cur.ry);
        }
    }
    const std::uint32_t attrs = attributes_for(Style);
    for (std::uint64_t i = 0; i < n; ++i) {  // out[0] = newest
        const GuestAddr s = out + i * kNpadStateSize;
        const DesktopPadState& st = g_history[(g_sampling - i) & 15];
        m.write<std::int64_t>(s + 0x00, static_cast<std::int64_t>(g_sampling - i));
        m.write<std::uint64_t>(s + 0x08, st.buttons);
        m.write<std::int32_t>(s + 0x10, st.lx);
        m.write<std::int32_t>(s + 0x14, st.ly);
        m.write<std::int32_t>(s + 0x18, st.rx);
        m.write<std::int32_t>(s + 0x1C, st.ry);
        m.write<std::uint32_t>(s + 0x20, attrs);
        m.write<std::uint32_t>(s + 0x24, 0u);
    }
    c.x[0] = n;
}

void get_six_axis_sensor_handles(GuestContext& c, GuestMemory& m) {  // (Handle* out, int count, const uint32& id, StyleSet)
    const std::uint32_t style = active_style();
    const std::uint64_t want = style == kStyleJoyDual ? 2u : 1u;
    std::uint64_t out = c.x[0], n = std::min<std::uint64_t>(static_cast<std::uint32_t>(c.x[1]), want);
    if (!m.contains(out, n * 4)) n = 0;
    for (std::uint32_t i = 0; i < n; ++i) m.write<std::uint32_t>(out + i * 4, i);
    if (g_vr_hid_active.load(std::memory_order_relaxed)) {
        static bool logged_handles = false;
        if (!logged_handles && n > 0) {
            logged_handles = true;
            log("hid: VR GetSixAxisSensorHandles(style=0x%x) -> %llu handle(s)", style,
                static_cast<unsigned long long>(n));
        }
    }
    c.x[0] = n;
}

void get_six_axis_sensor_states(GuestContext& c, GuestMemory& m) {  // (SixAxisSensorState* out, int count, const Handle&)
    const std::uint64_t out = c.x[0], n = std::min<std::uint64_t>(static_cast<std::uint32_t>(c.x[1]), 16);
    if (!n || !m.contains(out, n * kSixAxisStateSize)) {
        c.x[0] = 0;
        return;
    }
    const std::uint32_t hand_idx = (m.contains(c.x[2], 4) ? m.read<std::uint32_t>(c.x[2]) : 0u) & 1u;
    bool use_vr = false;
    VrSixAxisSample hist[16]{};
    std::uint64_t seq = g_sampling;
    if (g_vr_hid_active.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lk(g_vr_hid.mu);
        if (g_vr_hid.valid) {
            use_vr = true;
            // ARMS's punch detector (f_83bd8c8) skips if new_samples < 2 and its punch-curving gyro
            // integrator (f_832c66c) skips its entire loop if new_samples <= 2 (requires >= 3 per 60 Hz tick,
            // matching real 200 Hz Joy-Con cadence = 3.33 samples/tick). Guarantee at least 3 new samples
            // on every 60 Hz tick even if VR polling phase drifts relative to 60 Hz procCalc_.
            if (hand_idx == 0u) {
                const std::uint64_t delta =
                    (g_vr_hid.sixaxis_seq > g_vr_hid.last_delivered_seq[0])
                        ? (g_vr_hid.sixaxis_seq - g_vr_hid.last_delivered_seq[0])
                        : 0ull;
                if (delta < 3ull) {
                    const std::uint64_t pad_steps = 3ull - delta;
                    const std::size_t cur_slot = static_cast<std::size_t>(g_vr_hid.sixaxis_seq & kVrSixAxisRingMask);
                    const VrSixAxisSample hold0 = g_vr_hid.ring[0][cur_slot];
                    const VrSixAxisSample hold1 = g_vr_hid.ring[1][cur_slot];
                    for (std::uint64_t p = 0; p < pad_steps; ++p) {
                        ++g_vr_hid.sixaxis_seq;
                        const std::size_t s = static_cast<std::size_t>(g_vr_hid.sixaxis_seq & kVrSixAxisRingMask);
                        g_vr_hid.ring[0][s] = hold0;
                        g_vr_hid.ring[1][s] = hold1;
                    }
                }
            }
            seq = std::max(g_vr_hid.sixaxis_seq, g_sampling);
            g_vr_hid.last_delivered_seq[hand_idx] = seq;
            for (std::uint64_t i = 0; i < n; ++i) {
                hist[i] = g_vr_hid.ring[hand_idx][(g_vr_hid.sixaxis_seq - i) & kVrSixAxisRingMask];
            }
            static std::uint32_t logged_mask = 0;
            const std::uint32_t bit = 1u << hand_idx;
            if (!(logged_mask & bit)) {
                logged_mask |= bit;
                log("hid: VR SixAxisSensorStates 200Hz delivered for hand=%u (seq=%llu, acc=(%.2f,%.2f,%.2f), dir12=%.2f)",
                    hand_idx, static_cast<unsigned long long>(seq), hist[0].accel[0], hist[0].accel[1],
                    hist[0].accel[2], hist[0].dir[1][2]);
            }
        }
    }
    // HandMotionPad_update applies the exact orthogonal similarity transform P = [[-1,0,0],[0,0,1],[0,1,0]]
    // (P^2 = I): game_vec = P * sw_vec, game_dir = P * sw_dir * P.
    // Convert our InputSource-space VR samples by P so HandMotionPad reconstructs them bit-identically.
    const std::int64_t delta_ns = use_vr ? 5000000 : 16666667;  // 200 Hz Joy-Con IMU in VR vs 60 Hz desktop
    for (std::uint64_t i = 0; i < n; ++i) {
        const GuestAddr s = out + i * kSixAxisStateSize;
        std::memset(m.host(s), 0, kSixAxisStateSize);
        m.write<std::int64_t>(s + 0x00, delta_ns);
        m.write<std::int64_t>(s + 0x08, static_cast<std::int64_t>(seq - i));
        if (use_vr) {
            const VrSixAxisSample& src = hist[i];
            // Acceleration: sw = P * game = (-gx, +gz, +gy)
            m.write<float>(s + 0x10, -src.accel[0]);
            m.write<float>(s + 0x14, src.accel[2]);
            m.write<float>(s + 0x18, src.accel[1]);
            // Angular velocity: sw = P * game
            m.write<float>(s + 0x1C, -src.ang_vel[0]);
            m.write<float>(s + 0x20, src.ang_vel[2]);
            m.write<float>(s + 0x24, src.ang_vel[1]);
            // Angle: sw = P * game
            m.write<float>(s + 0x28, -src.angle[0]);
            m.write<float>(s + 0x2C, src.angle[2]);
            m.write<float>(s + 0x30, src.angle[1]);
            // Direction (Switch stores 3 column vectors dx, dy, dz at +0x34, +0x40, +0x4C):
            // D_sw = P * M * P (where src.dir[row][col] is row-major M).
            // dx = (+M[0][0], -M[2][0], -M[1][0])
            m.write<float>(s + 0x34, src.dir[0][0]);
            m.write<float>(s + 0x38, -src.dir[2][0]);
            m.write<float>(s + 0x3C, -src.dir[1][0]);
            // dy = (-M[0][2], +M[2][2], +M[1][2])
            m.write<float>(s + 0x40, -src.dir[0][2]);
            m.write<float>(s + 0x44, src.dir[2][2]);
            m.write<float>(s + 0x48, src.dir[1][2]);
            // dz = (-M[0][1], +M[2][1], +M[1][1])
            m.write<float>(s + 0x4C, -src.dir[0][1]);
            m.write<float>(s + 0x50, src.dir[2][1]);
            m.write<float>(s + 0x54, src.dir[1][1]);
        } else {
            m.write<float>(s + 0x10, 0.f);
            m.write<float>(s + 0x14, -1.f);  // 1 g resting gravity
            m.write<float>(s + 0x18, 0.f);
            m.write<float>(s + 0x34, 1.f);   // identity 3x3 direction matrix
            m.write<float>(s + 0x44, 1.f);
            m.write<float>(s + 0x54, 1.f);
        }
        m.write<std::uint32_t>(s + 0x58, 1u);  // IsConnected
    }
    c.x[0] = n;
}

void zero_out(GuestMemory& m, GuestAddr out, std::uint64_t size) {
    if (m.contains(out, size)) std::memset(m.host(out), 0, size);
}
// Unimplemented single-JoyCon Npad styles: zeroed states (attributes = not connected), returns 0 samples.
void get_npad_states_disconnected(GuestContext& c, GuestMemory& m) {
    const std::uint64_t n = static_cast<std::uint32_t>(c.x[1]);
    if (n <= 16) zero_out(m, c.x[0], n * kNpadStateSize);
    c.x[0] = 0;
}
void get_debug_pad_state(GuestContext& c, GuestMemory& m) { zero_out(m, c.x[0], 0x20); }  // DebugPadState: nothing pressed
void get_keyboard_state(GuestContext& c, GuestMemory& m) { zero_out(m, c.x[0], 0x30); }   // KeyboardState: no keys
void get_mouse_states(GuestContext& c, GuestMemory&) { c.x[0] = 0; }                       // int: no samples
// Result ShowControllerSupport(ControllerSupportResultInfo* out, const Arg&): one player on Npad No.1.
void show_controller_support(GuestContext& c, GuestMemory& m) {
    if (m.contains(c.x[0], 8)) {
        m.write<std::uint64_t>(c.x[0], 0);
        m.write<std::int8_t>(c.x[0] + 0, 1);     // playerCount = 1
        m.write<std::uint32_t>(c.x[0] + 4, 0u);  // selectedId = NpadId::No1
    }
    c.x[0] = 0;
}
void show_controller_support_arg_only(GuestContext& c, GuestMemory&) { c.x[0] = 0; }
void get_vibration_device_handles(GuestContext& c, GuestMemory& m) { get_six_axis_sensor_handles(c, m); }  // left, right
std::unordered_set<GuestAddr> g_vib_loaded;
GuestAddr g_vib_vfunc_thunk = 0;

void vib_vfunc_nop(GuestContext& c, GuestMemory&) {
    g_vib_loaded.erase(c.x[0]);
    c.x[0] = 0;
}

GuestAddr ensure_vib_vtable(GuestMemory& m) {
    if (!m.commit(kGuestHidVtables, 0x1000)) return 0;
    m.write<std::uint64_t>(kGuestHidVtables + 0x00, 0);
    m.write<std::uint64_t>(kGuestHidVtables + 0x08, 0);
    const GuestAddr slots = kGuestHidVtables + 0x10;
    if (m.read<std::uint64_t>(slots) != g_vib_vfunc_thunk) {
        for (std::size_t i = 0; i < 16; ++i) m.write<std::uint64_t>(slots + i * 8, g_vib_vfunc_thunk);
    }
    return slots;
}

void vib_conn_ctor(GuestContext& c, GuestMemory& m) {
    if (m.contains(c.x[0], 0x38)) std::memset(m.host(c.x[0] + 8), 0, 0x30);
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], ensure_vib_vtable(m));
}

void vib_target_ctor(GuestContext& c, GuestMemory& m) {
    if (m.contains(c.x[0], 0x40)) std::memset(m.host(c.x[0] + 8), 0, 0x38);
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], ensure_vib_vtable(m));
}

void vib_base_ctor(GuestContext& c, GuestMemory& m) {
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], ensure_vib_vtable(m));
}

void vib_player_ctor(GuestContext& c, GuestMemory& m) {
    g_vib_loaded.erase(c.x[0]);
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], ensure_vib_vtable(m));
}

void vib_load(GuestContext& c, GuestMemory&) {
    g_vib_loaded.insert(c.x[0]);
    c.x[0] = 0;  // ResultSuccess
}
void vib_unload(GuestContext& c, GuestMemory&) { g_vib_loaded.erase(c.x[0]); }
void vib_is_loaded(GuestContext& c, GuestMemory&) { c.x[0] = g_vib_loaded.count(c.x[0]) ? 1 : 0; }
void ret_false(GuestContext& c, GuestMemory&) { c.x[0] = 0; }

}  // namespace

void register_nn_hid(HleTable& t) {
    t.add("_ZN2nn3hid13GetNpadStatesEPNS0_16NpadJoyLeftStateEiRKj", get_npad_states_disconnected);
    t.add("_ZN2nn3hid13GetNpadStatesEPNS0_17NpadJoyRightStateEiRKj", get_npad_states_disconnected);
    t.add("_ZN2nn3hid16GetDebugPadStateEPNS0_13DebugPadStateE", get_debug_pad_state);
    t.add("_ZN2nn3hid16GetKeyboardStateEPNS0_13KeyboardStateE", get_keyboard_state);
    t.add("_ZN2nn3hid14GetMouseStatesEPNS0_10MouseStateEi", get_mouse_states);
    t.add("_ZN2nn3hid21ShowControllerSupportEPNS0_27ControllerSupportResultInfoERKNS0_20ControllerSupportArgE",
          show_controller_support);
    t.add("_ZN2nn3hid21ShowControllerSupportERKNS0_20ControllerSupportArgE", show_controller_support_arg_only);
    t.add("_ZN2nn3hid25GetVibrationDeviceHandlesEPNS0_21VibrationDeviceHandleEiRKjNS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE",
          get_vibration_device_handles);
    // Configuration, sensors and vibration: accepted and ignored.
    for (const char* n : {"_ZN2nn3hid18InitializeDebugPadEv", "_ZN2nn3hid18InitializeKeyboardEv", "_ZN2nn3hid15InitializeMouseEv",
                          "_ZN2nn3hid14DisconnectNpadERKj", "_ZN2nn3hid18SetNpadJoyHoldTypeENS0_15NpadJoyHoldTypeE",
                          "_ZN2nn3hid18StartSixAxisSensorERKNS0_19SixAxisSensorHandleE", "_ZN2nn3hid18SwapNpadAssignmentERKjS2_",
                          "_ZN2nn3hid22SetSupportedNpadIdTypeEPKjm", "_ZN2nn3hid23MergeSingleJoyAsDualJoyERKjS2_",
                          "_ZN2nn3hid24SetSupportedNpadStyleSetENS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE",
                          "_ZN2nn3hid25SetGyroscopeZeroDriftModeERKNS0_19SixAxisSensorHandleERKNS0_22GyroscopeZeroDriftModeE",
                          "_ZN2nn3hid30SetNpadJoyAssignmentModeSingleERKjNS0_17NpadJoyDeviceTypeE",
                          "_ZN2nn3hid18SendVibrationValueERKNS0_21VibrationDeviceHandleERKNS0_14VibrationValueE",
                          "_ZN2nn3hid25InitializeVibrationDeviceERKNS0_21VibrationDeviceHandleE",
                          "_ZN2nn3hid13VibrationNode6UpdateEv",
                          "_ZN2nn3hid14VibrationMixer20OnNextSampleRequiredEPNS0_14VibrationValueEPNS_4util13IntrusiveListINS0_23VibrationNodeConnectionENS4_27IntrusiveListBaseNodeTraitsIS6_S6_EEEE",
                          "_ZN2nn3hid14VibrationMixerD2Ev",
                          "_ZN2nn3hid15VibrationPlayer18SetCurrentPositionEi",
                          "_ZN2nn3hid15VibrationPlayer20OnNextSampleRequiredEPNS0_14VibrationValueEPNS_4util13IntrusiveListINS0_23VibrationNodeConnectionENS4_27IntrusiveListBaseNodeTraitsIS6_S6_EEEE",
                          "_ZN2nn3hid15VibrationPlayer4PlayEv", "_ZN2nn3hid15VibrationPlayer4StopEv",
                          "_ZN2nn3hid15VibrationTarget24SetVibrationDeviceHandleERKNS0_21VibrationDeviceHandleE",
                          "_ZN2nn3hid15VibrationTarget26UnsetVibrationDeviceHandleEv",
                          "_ZN2nn3hid15VibrationTargetD1Ev", "_ZN2nn3hid15VibrationWriter5WriteERKNS0_14VibrationValueE",
                          "_ZN2nn3hid23VibrationNodeConnection13SetModulationERKNS0_19VibrationModulationE",
                          "_ZN2nn3hid23VibrationNodeConnection7ConnectEPNS0_13VibrationNodeES3_",
                          "_ZN2nn3hid23VibrationNodeConnectionD1Ev"})
        t.add(n, nop);
    static std::mutex lock;  // host state shared by all guest threads
    t.serialize = &lock;
    g_vib_vfunc_thunk = t.add("__armsvr_hid_vib_vfunc", vib_vfunc_nop);
    t.add("_ZN2nn3hid23VibrationNodeConnectionC1Ev", vib_conn_ctor);
    t.add("_ZN2nn3hid23VibrationNodeConnectionC2Ev", vib_conn_ctor);
    t.add("_ZN2nn3hid15VibrationTargetC1Ev", vib_target_ctor);
    t.add("_ZN2nn3hid15VibrationTargetC2Ev", vib_target_ctor);
    t.add("_ZN2nn3hid14VibrationMixerC2Ev", vib_base_ctor);
    t.add("_ZN2nn3hid15VibrationWriterC1Ev", vib_base_ctor);
    t.add("_ZN2nn3hid15VibrationPlayer4LoadEPKvm", vib_load);
    t.add("_ZN2nn3hid15VibrationPlayer6UnloadEv", vib_unload);
    t.add("_ZN2nn3hid15VibrationPlayerC2Ev", vib_player_ctor);
    t.add("_ZN2nn3hid15VibrationPlayerD2Ev", vib_unload);
    t.add("_ZNK2nn3hid15VibrationPlayer8IsLoadedEv", vib_is_loaded);
    t.add("_ZNK2nn3hid15VibrationPlayer9IsPlayingEv", ret_false);
    t.add("_ZNK2nn3hid15VibrationPlayer6IsLoopEv", ret_false);
    for (const char* n : {"_ZN2nn3hid14InitializeNpadEv"}) t.add(n, nop);
    t.add("_ZN2nn3hid15GetNpadStyleSetERKj", get_npad_style_set);
    t.add("_ZN2nn3hid13GetNpadStatesEPNS0_16NpadFullKeyStateEiRKj", get_npad_states_for<kStyleFullKey>);
    t.add("_ZN2nn3hid13GetNpadStatesEPNS0_17NpadHandheldStateEiRKj", get_npad_states_for<kStyleHandheld>);
    t.add("_ZN2nn3hid13GetNpadStatesEPNS0_16NpadJoyDualStateEiRKj", get_npad_states_for<kStyleJoyDual>);
    t.add("_ZN2nn3hid23GetSixAxisSensorHandlesEPNS0_19SixAxisSensorHandleEiRKjNS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE",
          get_six_axis_sensor_handles);
    t.add("_ZN2nn3hid22GetSixAxisSensorStatesEPNS0_18SixAxisSensorStateEiRKNS0_19SixAxisSensorHandleE",
          get_six_axis_sensor_states);
    t.serialize = nullptr;
}

void nn_hid_set_vr_active(bool active) { g_vr_hid_active.store(active, std::memory_order_relaxed); }

bool nn_hid_is_vr_active() { return g_vr_hid_active.load(std::memory_order_relaxed); }

void nn_hid_set_vr_state(const DesktopPadState& pad, const float accel[2][3], const float dir[2][3][4],
                         const float ang_vel[2][3], const float angle[2][3], bool valid) {
    std::lock_guard<std::mutex> lk(g_vr_hid.mu);
    const bool was_valid = g_vr_hid.valid;
    g_vr_hid.valid = valid;
    if (!valid) {
        g_vr_hid.pad = {};
        g_vr_hid.has_push_tp = false;
        g_vr_hid.sub_sample_accum = 0.0;
        return;
    }
    g_vr_hid.pad = pad;

    VrSixAxisSample cur[2]{};
    for (int h = 0; h < 2; ++h) {
        std::memcpy(cur[h].accel, accel[h], sizeof(cur[h].accel));
        std::memcpy(cur[h].dir, dir[h], sizeof(cur[h].dir));
        std::memcpy(cur[h].ang_vel, ang_vel[h], sizeof(cur[h].ang_vel));
        std::memcpy(cur[h].angle, angle[h], sizeof(cur[h].angle));
    }

    const auto now = std::chrono::steady_clock::now();
    if (!was_valid) {
        for (int h = 0; h < 2; ++h) {
            g_vr_hid.prev[h] = cur[h];
            for (std::size_t k = 0; k < kVrSixAxisRingSize; ++k) g_vr_hid.ring[h][k] = cur[h];
        }
        g_vr_hid.last_push_tp = now;
        g_vr_hid.has_push_tp = true;
        g_vr_hid.sub_sample_accum = 0.0;
        g_vr_hid.sixaxis_seq += 3u;
        g_vr_hid.last_delivered_seq[0] = g_vr_hid.sixaxis_seq - 3u;
        g_vr_hid.last_delivered_seq[1] = g_vr_hid.sixaxis_seq - 3u;
        return;
    }

    double dt_sec = 1.0 / 90.0;
    if (g_vr_hid.has_push_tp) {
        dt_sec = std::chrono::duration<double>(now - g_vr_hid.last_push_tp).count();
        dt_sec = std::clamp(dt_sec, 0.002, 0.050);
    }
    g_vr_hid.last_push_tp = now;
    g_vr_hid.has_push_tp = true;

    // Synthesize 200 Hz Joy-Con SixAxis sub-samples (~3.33 samples per 60 Hz game tick) by linearly
    // interpolating from previous to current Touch IMU state.
    g_vr_hid.sub_sample_accum += dt_sec * 200.0;
    int steps = static_cast<int>(g_vr_hid.sub_sample_accum);
    if (steps < 1) steps = 1;
    if (steps > 8) steps = 8;
    g_vr_hid.sub_sample_accum = std::clamp(g_vr_hid.sub_sample_accum - static_cast<double>(steps), 0.0, 2.0);

    for (int step = 1; step <= steps; ++step) {
        const float t = static_cast<float>(step) / static_cast<float>(steps);
        ++g_vr_hid.sixaxis_seq;
        const std::size_t slot = static_cast<std::size_t>(g_vr_hid.sixaxis_seq & kVrSixAxisRingMask);
        for (int h = 0; h < 2; ++h) {
            g_vr_hid.ring[h][slot] = lerp_sixaxis(g_vr_hid.prev[h], cur[h], t);
        }
    }
    g_vr_hid.prev[0] = cur[0];
    g_vr_hid.prev[1] = cur[1];
}

}  // namespace armsvr

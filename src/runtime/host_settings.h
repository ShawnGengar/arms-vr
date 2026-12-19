#pragma once
// Persistent host/emulator settings stored in arms_vr.ini (FPS counter overlay, preferred audio output
// device, swapchain present mode, target FPS, window mode, resolution scale, anisotropic
// filtering, and post-processing/upscaling). Thread-safe for reads from the render/audio threads and
// writes from the launcher or Win32 settings dialog.
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace armsvr {

enum class PresentModePref : std::uint8_t {
    Auto = 0,     // Prefer MAILBOX if supported, otherwise FIFO
    Fifo = 1,     // Always FIFO (VSync)
    Mailbox = 2,  // Prefer MAILBOX, fallback FIFO
};

enum class WindowMode : std::uint8_t {
    Windowed = 0,
    Borderless = 1,
    Fullscreen = 2,
};

enum class ResolutionScale : std::uint8_t {
    X1 = 0,    // 1x (1080p native)
    X1_5 = 1,  // 1.5x (1440p)
    X2 = 2,    // 2x (4K)
};

enum class AnisotropyLevel : std::uint8_t {
    Off = 0,
    X4 = 4,
    X8 = 8,
    X16 = 16,
};

enum class PostProcessMode : std::uint8_t {
    Off = 0,
    Fxaa = 1,
    Fsr1 = 2,
};

enum class ControllerStyle : std::uint8_t {
    Auto = 0,        // Xbox/Quest 3 when VR or XInput active, otherwise Nintendo physical layout
    Nintendo = 1,    // Nintendo Switch / Joy-Con physical button positions
    XboxQuest3 = 2,  // Letter-matched Xbox / Meta Quest 3 (A/B right, X/Y left)
    PlayStation = 3, // PlayStation Cross/Circle/Triangle/Square labels + Western confirm/back
};

// All 13 languages bundled in ARMS v5.4.1 RomFS (Message/* and Font/BmpFont_*), plus Auto (Windows UI language).
enum class GameLanguage : std::uint8_t {
    Auto = 0,
    EnUs = 1,   // USen ("en-US")
    Ja = 2,     // JPja ("ja")
    It = 3,     // EUit ("it")
    Fr = 4,     // EUfr ("fr")
    FrCa = 5,   // USfr ("fr-CA")
    De = 6,     // EUde ("de")
    Es = 7,     // EUes ("es")
    Es419 = 8,  // USes ("es-419")
    Nl = 9,     // EUnl ("nl")
    Ru = 10,    // EUru ("ru")
    Ko = 11,    // KRko ("ko")
    ZhCn = 12,  // CNzh ("zh-CN")
    ZhTw = 13,  // TWzh ("zh-TW")
};

// Presentation target FPS. ARMS's simulation/physics (procCalc_) uses a fixed 1/60 s step (no global dt), so at
// >60 FPS (90/120/144/240/Unlocked) rendering/presentation runs at the chosen target rate while procCalc_ stays
// gated at 60 Hz to preserve real 1x gameplay speed without fast-forward.
enum class TargetFps : std::uint16_t {
    Unlocked = 0,
    Fps60 = 60,
    Fps90 = 90,
    Fps120 = 120,
    Fps144 = 144,
    Fps240 = 240,
};
inline constexpr std::uint32_t target_fps_hz(TargetFps f) { return static_cast<std::uint32_t>(f); }

struct HostSettings {
    bool show_fps = false;
    std::string audio_device_id;  // empty = Windows default multimedia endpoint
    PresentModePref present_mode = PresentModePref::Auto;
    TargetFps target_fps = TargetFps::Fps60;
    WindowMode window_mode = WindowMode::Windowed;
    ResolutionScale resolution_scale = ResolutionScale::X1;
    AnisotropyLevel anisotropy = AnisotropyLevel::Off;
    PostProcessMode post_process = PostProcessMode::Off;
    ControllerStyle controller_style = ControllerStyle::Auto;
    GameLanguage language = GameLanguage::Auto;
    float vr_world_scale = 12.5f;    // ARMS game units per metre in 6DOF VR [4.0 .. 40.0]
    float vr_fp_height = 1.43f;      // First-person eye height above fighter root in metres [0.6 .. 2.2] (~17.88 game units)
    float vr_fp_forward = 0.33f;     // First-person forward offset past skull in metres [0.0 .. 0.8]
    float vr_stereo_gamma = 1.12f;   // StereoProjection linear gamma power [0.5 .. 2.0] (1.0 = exact sRGB identity)
    bool vr_fxaa = true;             // FXAA anti-aliasing in OpenXR stereo eye blit
    bool vr_sharpening = true;       // Subtle contrast-adaptive sharpening in OpenXR stereo eye blit
    bool vr_desktop_mirror = true;   // Desktop mirror window in VR (true = 30 Hz non-blocking, false = off for max FPS)
    bool vr_skip_eye1_shadows = true;// Skip DepthShadow regeneration on Eye 1 (reuse Eye 0 shadow maps)
    bool vr_dynamic_res = false;     // Allow ARMS native dynamic internal resolution scaler in VR (false = locked 1080p)

    bool operator==(const HostSettings&) const = default;
};

struct LaunchCliArgs {
    std::filesystem::path extracted = "extracted";
    std::filesystem::path data_dir;    // optional --data <dir> override (otherwise RECOMPLAUNCHER_DATA or CWD)
    std::filesystem::path update_nsp;  // optional --update <path> (ARMS v5.4.1 update NSP)
    std::filesystem::path prod_keys;   // optional --prod-keys <path>
    std::filesystem::path title_keys;  // optional --title-keys <path>
    bool prepare = false;              // --prepare: windowless extraction mode (RecompLauncher)
    bool keep_going = false;
    bool vr_mode = false;
    bool no_launcher = false;
    bool force_launcher = false;
};

const char* present_mode_pref_to_string(PresentModePref mode);
PresentModePref present_mode_pref_from_string(std::string_view s);

const char* window_mode_to_string(WindowMode mode);
WindowMode window_mode_from_string(std::string_view s);

const char* resolution_scale_to_string(ResolutionScale scale);
ResolutionScale resolution_scale_from_string(std::string_view s);

const char* anisotropy_level_to_string(AnisotropyLevel level);
AnisotropyLevel anisotropy_level_from_string(std::string_view s);

const char* post_process_mode_to_string(PostProcessMode mode);
PostProcessMode post_process_mode_from_string(std::string_view s);

const char* controller_style_to_string(ControllerStyle style);
ControllerStyle controller_style_from_string(std::string_view s);
ControllerStyle resolve_controller_style(ControllerStyle pref, bool vr_active, bool xinput_connected);

const char* game_language_to_string(GameLanguage lang);
GameLanguage game_language_from_string(std::string_view s);
GameLanguage detect_system_game_language();
GameLanguage resolve_game_language(GameLanguage pref);
const char* game_language_nvn_code(GameLanguage lang);

inline constexpr GameLanguage kGameLanguageChoices[14] = {
    GameLanguage::Auto, GameLanguage::EnUs, GameLanguage::Ja,    GameLanguage::It,   GameLanguage::Fr,
    GameLanguage::FrCa, GameLanguage::De,   GameLanguage::Es,    GameLanguage::Es419, GameLanguage::Nl,
    GameLanguage::Ru,   GameLanguage::Ko,   GameLanguage::ZhCn,  GameLanguage::ZhTw,
};
inline constexpr const wchar_t* kGameLanguageNativeNames[13] = {
    L"English (US)",
    L"日本語 (Japanese)",
    L"Italiano",
    L"Français (Europe)",
    L"Français (Canada)",
    L"Deutsch",
    L"Español (España)",
    L"Español (Latinoamérica)",
    L"Nederlands",
    L"Русский (Russian)",
    L"한국어 (Korean)",
    L"简体中文 (Simplified Chinese)",
    L"繁體中文 (Traditional Chinese)",
};
inline int game_language_index(GameLanguage lang) {
    for (int i = 0; i < 14; ++i)
        if (kGameLanguageChoices[i] == lang) return i;
    return 0;
}
inline GameLanguage game_language_from_index(long long i) {
    return (i >= 0 && i < 14) ? kGameLanguageChoices[i] : GameLanguage::Auto;
}

inline constexpr ControllerStyle kControllerStyleChoices[] = {
    ControllerStyle::Auto,
    ControllerStyle::Nintendo,
    ControllerStyle::XboxQuest3,
    ControllerStyle::PlayStation,
};
inline constexpr const wchar_t* kControllerStyleLabels[] = {
    L"Auto (Rileva VR / Gamepad)",
    L"Nintendo (Switch / Joy-Con)",
    L"Xbox / Meta Quest 3",
    L"PlayStation",
};
inline int controller_style_index(ControllerStyle style) {
    for (int i = 0; i < 4; ++i)
        if (kControllerStyleChoices[i] == style) return i;
    return 0;
}
inline ControllerStyle controller_style_from_index(long long i) {
    return (i >= 0 && i < 4) ? kControllerStyleChoices[i] : ControllerStyle::Auto;
}

const char* target_fps_to_string(TargetFps fps);
TargetFps target_fps_from_string(std::string_view s);

// Combo-box order shared by the launcher and the F1 menu: 60, 90, 120, 144, 240, Unlocked.
inline constexpr TargetFps kTargetFpsChoices[] = {TargetFps::Fps60,  TargetFps::Fps90,  TargetFps::Fps120,
                                                  TargetFps::Fps144, TargetFps::Fps240, TargetFps::Unlocked};
inline constexpr const wchar_t* kTargetFpsLabels[] = {L"60 FPS (nativo, consigliato)", L"90 FPS", L"120 FPS",
                                                      L"144 FPS", L"240 FPS", L"Sbloccato"};
inline int target_fps_index(TargetFps f) {
    for (int i = 0; i < 6; ++i)
        if (kTargetFpsChoices[i] == f) return i;
    return 0;
}
inline TargetFps target_fps_from_index(long long i) { return (i >= 0 && i < 6) ? kTargetFpsChoices[i] : TargetFps::Fps60; }

LaunchCliArgs parse_launch_cli_args(int argc, const char* const* argv);

// Pure INI serialization/parsing (unit-tested without touching disk).
std::string serialize_host_settings(const HostSettings& s);
HostSettings parse_host_settings(std::string_view ini_text);

// File I/O helpers (atomic write via temp file + replace).
void set_host_data_dir(const std::filesystem::path& dir);
std::filesystem::path host_data_dir();  // --data override, then RECOMPLAUNCHER_DATA, else empty (legacy CWD)
std::filesystem::path default_settings_path();
bool load_host_settings_from_file(const std::filesystem::path& path, HostSettings& out);
bool save_host_settings_to_file(const std::filesystem::path& path, const HostSettings& s);

// Process-wide thread-safe settings state (lazy-loaded from arms_vr.ini on first access).
HostSettings host_settings();
void update_host_settings(const HostSettings& s, bool save = true);

// Lock-free fast paths for per-frame render queries.
bool host_show_fps();
PresentModePref host_present_mode_pref();
TargetFps host_target_fps();
std::uint32_t host_target_fps_hz();  // 0 = unlocked
WindowMode host_window_mode();
ResolutionScale host_resolution_scale();
std::uint32_t host_resolution_scale_num();  // 2 (1x), 3 (1.5x), 4 (2x)
AnisotropyLevel host_anisotropy();
std::uint8_t host_anisotropy_max();  // 0, 4, 8, or 16
PostProcessMode host_post_process();
ControllerStyle host_controller_style();
GameLanguage host_language();
GameLanguage host_effective_language();
float host_vr_world_scale();
float host_vr_fp_height();
float host_vr_fp_forward();
float host_vr_stereo_gamma();
bool host_vr_fxaa();
bool host_vr_sharpening();
bool host_vr_desktop_mirror();
bool host_vr_skip_eye1_shadows();
bool host_vr_dynamic_res();

}  // namespace armsvr

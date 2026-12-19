#include "runtime/host_settings.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace armsvr {
namespace {

std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    return out;
}

bool parse_bool(std::string_view v, bool fallback) {
    const std::string low = to_lower_ascii(trim_sv(v));
    if (low == "1" || low == "true" || low == "yes" || low == "on") return true;
    if (low == "0" || low == "false" || low == "no" || low == "off") return false;
    return fallback;
}

float parse_clamped_float(std::string_view v, float fallback, float lo, float hi) {
    const std::string s(trim_sv(v));
    if (s.empty()) return fallback;
    char* end = nullptr;
    const float f = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || !std::isfinite(f)) return fallback;
    return std::clamp(f, lo, hi);
}

std::string format_ini_float(float v) {
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
    return std::string(buf);
}

std::string sanitize_ini_value(std::string_view v) {
    std::string out;
    out.reserve(v.size());
    for (char ch : v) {
        if (ch == '\r' || ch == '\n') continue;
        out.push_back(ch);
    }
    return out;
}

struct GlobalSettingsState {
    std::mutex mu;
    bool loaded = false;
    HostSettings settings{};
    std::atomic<bool> show_fps{false};
    std::atomic<std::uint8_t> present_mode{static_cast<std::uint8_t>(PresentModePref::Auto)};
    std::atomic<std::uint16_t> target_fps{static_cast<std::uint16_t>(TargetFps::Fps60)};
    std::atomic<std::uint8_t> window_mode{static_cast<std::uint8_t>(WindowMode::Windowed)};
    std::atomic<std::uint8_t> resolution_scale{static_cast<std::uint8_t>(ResolutionScale::X1)};
    std::atomic<std::uint8_t> anisotropy{static_cast<std::uint8_t>(AnisotropyLevel::Off)};
    std::atomic<std::uint8_t> post_process{static_cast<std::uint8_t>(PostProcessMode::Off)};
    std::atomic<std::uint8_t> controller_style{static_cast<std::uint8_t>(ControllerStyle::Auto)};
    std::atomic<std::uint8_t> language{static_cast<std::uint8_t>(GameLanguage::Auto)};
    std::atomic<float> vr_world_scale{12.5f};
    std::atomic<float> vr_fp_height{1.43f};
    std::atomic<float> vr_fp_forward{0.33f};
    std::atomic<float> vr_stereo_gamma{1.12f};
    std::atomic<bool> vr_fxaa{true};
    std::atomic<bool> vr_sharpening{true};
    std::atomic<bool> vr_desktop_mirror{true};
    std::atomic<bool> vr_skip_eye1_shadows{true};
    std::atomic<bool> vr_dynamic_res{false};
    std::atomic<bool> initialized_fast{false};

    void sync_atomics_locked() {
        bool fps = settings.show_fps;
        if (const char* env_fps = std::getenv("ARMSVR_SHOW_FPS"); env_fps && env_fps[0])
            fps = parse_bool(env_fps, fps);
        show_fps.store(fps, std::memory_order_relaxed);
        present_mode.store(static_cast<std::uint8_t>(settings.present_mode), std::memory_order_relaxed);
        target_fps.store(static_cast<std::uint16_t>(settings.target_fps), std::memory_order_relaxed);
        window_mode.store(static_cast<std::uint8_t>(settings.window_mode), std::memory_order_relaxed);
        resolution_scale.store(static_cast<std::uint8_t>(settings.resolution_scale), std::memory_order_relaxed);
        anisotropy.store(static_cast<std::uint8_t>(settings.anisotropy), std::memory_order_relaxed);
        post_process.store(static_cast<std::uint8_t>(settings.post_process), std::memory_order_relaxed);
        controller_style.store(static_cast<std::uint8_t>(settings.controller_style), std::memory_order_relaxed);
        GameLanguage lang = settings.language;
        if (const char* e = std::getenv("ARMSVR_LANGUAGE"); e && e[0])
            lang = game_language_from_string(e);
        language.store(static_cast<std::uint8_t>(lang), std::memory_order_relaxed);
        vr_world_scale.store(std::clamp(settings.vr_world_scale, 4.0f, 40.0f), std::memory_order_relaxed);
        vr_fp_height.store(std::clamp(settings.vr_fp_height, 0.6f, 2.2f), std::memory_order_relaxed);
        vr_fp_forward.store(std::clamp(settings.vr_fp_forward, 0.0f, 0.8f), std::memory_order_relaxed);
        vr_stereo_gamma.store(std::clamp(settings.vr_stereo_gamma, 0.5f, 2.0f), std::memory_order_relaxed);
        bool fxaa = settings.vr_fxaa;
        if (const char* e = std::getenv("ARMSVR_VR_FXAA"); e && e[0]) fxaa = parse_bool(e, fxaa);
        vr_fxaa.store(fxaa, std::memory_order_relaxed);
        bool sharp = settings.vr_sharpening;
        if (const char* e = std::getenv("ARMSVR_VR_SHARPENING"); e && e[0]) sharp = parse_bool(e, sharp);
        vr_sharpening.store(sharp, std::memory_order_relaxed);
        bool mirror = settings.vr_desktop_mirror;
        if (const char* e = std::getenv("ARMSVR_VR_MIRROR"); e && e[0]) mirror = parse_bool(e, mirror);
        vr_desktop_mirror.store(mirror, std::memory_order_relaxed);
        bool skip_sh = settings.vr_skip_eye1_shadows;
        if (const char* e = std::getenv("ARMSVR_VR_EYE1_SHADOWS"); e && e[0])
            skip_sh = !parse_bool(e, !skip_sh);  // legacy env: 1 = full Eye 1 shadows, 0 = skip
        vr_skip_eye1_shadows.store(skip_sh, std::memory_order_relaxed);
        bool dynres = settings.vr_dynamic_res;
        if (const char* e = std::getenv("ARMSVR_ALLOW_DYNRES"); e && e[0]) dynres = parse_bool(e, dynres);
        vr_dynamic_res.store(dynres, std::memory_order_relaxed);
        initialized_fast.store(true, std::memory_order_release);
    }

    void ensure_loaded_locked() {
        if (loaded) return;
        loaded = true;
        HostSettings from_disk{};
        if (load_host_settings_from_file(default_settings_path(), from_disk)) {
            settings = std::move(from_disk);
        } else if (const char* mode = std::getenv("RECOMPLAUNCHER_MODE");
                   mode && to_lower_ascii(trim_sv(mode)) == "bigpicture") {
            settings.window_mode = WindowMode::Borderless;
        }
        sync_atomics_locked();
    }
};

GlobalSettingsState& global_state() {
    static GlobalSettingsState st;
    return st;
}

void ensure_fast_initialized() {
    auto& gs = global_state();
    if (!gs.initialized_fast.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(gs.mu);
        gs.ensure_loaded_locked();
    }
}

}  // namespace

const char* present_mode_pref_to_string(PresentModePref mode) {
    switch (mode) {
        case PresentModePref::Fifo: return "fifo";
        case PresentModePref::Mailbox: return "mailbox";
        case PresentModePref::Auto:
        default: return "auto";
    }
}

PresentModePref present_mode_pref_from_string(std::string_view s) {
    const std::string low = to_lower_ascii(trim_sv(s));
    if (low == "fifo" || low == "vsync") return PresentModePref::Fifo;
    if (low == "mailbox") return PresentModePref::Mailbox;
    return PresentModePref::Auto;
}

const char* window_mode_to_string(WindowMode mode) {
    switch (mode) {
        case WindowMode::Borderless: return "borderless";
        case WindowMode::Fullscreen: return "fullscreen";
        case WindowMode::Windowed:
        default: return "windowed";
    }
}

WindowMode window_mode_from_string(std::string_view s) {
    const std::string low = to_lower_ascii(trim_sv(s));
    if (low == "borderless" || low == "borderless_fullscreen" || low == "borderless-fullscreen")
        return WindowMode::Borderless;
    if (low == "fullscreen") return WindowMode::Fullscreen;
    return WindowMode::Windowed;
}

const char* resolution_scale_to_string(ResolutionScale scale) {
    switch (scale) {
        case ResolutionScale::X1_5: return "1.5x";
        case ResolutionScale::X2: return "2x";
        case ResolutionScale::X1:
        default: return "1x";
    }
}

ResolutionScale resolution_scale_from_string(std::string_view s) {
    const std::string low = to_lower_ascii(trim_sv(s));
    if (low == "1.5x" || low == "1.5" || low == "1440p") return ResolutionScale::X1_5;
    if (low == "2x" || low == "2" || low == "2.0" || low == "4k") return ResolutionScale::X2;
    return ResolutionScale::X1;
}

const char* anisotropy_level_to_string(AnisotropyLevel level) {
    switch (level) {
        case AnisotropyLevel::X4: return "4x";
        case AnisotropyLevel::X8: return "8x";
        case AnisotropyLevel::X16: return "16x";
        case AnisotropyLevel::Off:
        default: return "off";
    }
}

AnisotropyLevel anisotropy_level_from_string(std::string_view s) {
    const std::string low = to_lower_ascii(trim_sv(s));
    if (low == "4x" || low == "4") return AnisotropyLevel::X4;
    if (low == "8x" || low == "8") return AnisotropyLevel::X8;
    if (low == "16x" || low == "16") return AnisotropyLevel::X16;
    return AnisotropyLevel::Off;
}

const char* post_process_mode_to_string(PostProcessMode mode) {
    switch (mode) {
        case PostProcessMode::Fxaa: return "fxaa";
        case PostProcessMode::Fsr1: return "fsr1";
        case PostProcessMode::Off:
        default: return "off";
    }
}

PostProcessMode post_process_mode_from_string(std::string_view s) {
    const std::string low = to_lower_ascii(trim_sv(s));
    if (low == "fxaa") return PostProcessMode::Fxaa;
    if (low == "fsr1" || low == "fsr" || low == "fsr1.0") return PostProcessMode::Fsr1;
    return PostProcessMode::Off;
}

const char* controller_style_to_string(ControllerStyle style) {
    switch (style) {
        case ControllerStyle::Nintendo: return "nintendo";
        case ControllerStyle::XboxQuest3: return "xbox_quest3";
        case ControllerStyle::PlayStation: return "playstation";
        case ControllerStyle::Auto:
        default: return "auto";
    }
}

ControllerStyle controller_style_from_string(std::string_view s) {
    const std::string low = to_lower_ascii(trim_sv(s));
    if (low == "nintendo" || low == "switch" || low == "joycon" || low == "joy-con")
        return ControllerStyle::Nintendo;
    if (low == "xbox_quest3" || low == "xbox" || low == "quest" || low == "quest3" ||
        low == "meta_quest3" || low == "meta")
        return ControllerStyle::XboxQuest3;
    if (low == "playstation" || low == "ps" || low == "ps4" || low == "ps5" ||
        low == "dualsense" || low == "dualshock")
        return ControllerStyle::PlayStation;
    return ControllerStyle::Auto;
}

ControllerStyle resolve_controller_style(ControllerStyle pref, bool vr_active, bool xinput_connected) {
    if (pref != ControllerStyle::Auto) return pref;
    if (vr_active) return ControllerStyle::XboxQuest3;
    if (const char* pad = std::getenv("RECOMPLAUNCHER_PAD"); pad && pad[0]) {
        const std::string low = to_lower_ascii(trim_sv(pad));
        if (low == "playstation") return ControllerStyle::PlayStation;
        if (low == "xbox") return ControllerStyle::XboxQuest3;
    }
    return xinput_connected ? ControllerStyle::XboxQuest3 : ControllerStyle::Nintendo;
}

const char* game_language_to_string(GameLanguage lang) {
    switch (lang) {
        case GameLanguage::EnUs:  return "en-US";
        case GameLanguage::Ja:    return "ja";
        case GameLanguage::It:    return "it";
        case GameLanguage::Fr:    return "fr";
        case GameLanguage::FrCa:  return "fr-CA";
        case GameLanguage::De:    return "de";
        case GameLanguage::Es:    return "es";
        case GameLanguage::Es419: return "es-419";
        case GameLanguage::Nl:    return "nl";
        case GameLanguage::Ru:    return "ru";
        case GameLanguage::Ko:    return "ko";
        case GameLanguage::ZhCn:  return "zh-CN";
        case GameLanguage::ZhTw:  return "zh-TW";
        case GameLanguage::Auto:
        default:                  return "auto";
    }
}

GameLanguage game_language_from_string(std::string_view s) {
    std::string low = to_lower_ascii(trim_sv(s));
    std::replace(low.begin(), low.end(), '_', '-');
    if (low.empty() || low == "auto" || low == "system") return GameLanguage::Auto;
    if (low == "en-us" || low == "en-gb" || low == "usen" || low == "euen" || low == "en" || low.starts_with("en-"))
        return GameLanguage::EnUs;
    if (low == "ja" || low == "jpja" || low.starts_with("ja-")) return GameLanguage::Ja;
    if (low == "it" || low == "euit" || low.starts_with("it-")) return GameLanguage::It;
    if (low == "fr-ca" || low == "usfr") return GameLanguage::FrCa;
    if (low == "fr" || low == "eufr" || low.starts_with("fr-")) return GameLanguage::Fr;
    if (low == "de" || low == "eude" || low.starts_with("de-")) return GameLanguage::De;
    if (low == "es-es" || low == "eues" || low == "es") return GameLanguage::Es;
    if (low == "es-419" || low == "uses" || low.starts_with("es-")) return GameLanguage::Es419;
    if (low == "nl" || low == "eunl" || low.starts_with("nl-")) return GameLanguage::Nl;
    if (low == "ru" || low == "euru" || low.starts_with("ru-")) return GameLanguage::Ru;
    if (low == "ko" || low == "krko" || low.starts_with("ko-")) return GameLanguage::Ko;
    if (low == "zh-tw" || low == "zh-hk" || low == "zh-mo" || low == "twzh" || low.starts_with("zh-hant"))
        return GameLanguage::ZhTw;
    if (low == "zh-cn" || low == "zh-sg" || low == "cnzh" || low == "zh" || low.starts_with("zh-hans") ||
        low.starts_with("zh-"))
        return GameLanguage::ZhCn;
    return GameLanguage::Auto;
}

GameLanguage detect_system_game_language() {
#ifdef _WIN32
    ULONG num_langs = 0;
    ULONG buf_chars = 0;
    if (GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &num_langs, nullptr, &buf_chars) && buf_chars > 0) {
        std::wstring buf(buf_chars, L'\0');
        if (GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &num_langs, buf.data(), &buf_chars)) {
            const wchar_t* p = buf.c_str();
            const wchar_t* end = buf.c_str() + buf_chars;
            while (p < end && *p) {
                std::string tag;
                while (p < end && *p) {
                    if (*p < 0x80) tag.push_back(static_cast<char>(*p));
                    ++p;
                }
                ++p;
                const GameLanguage detected = game_language_from_string(tag);
                if (detected != GameLanguage::Auto) return detected;
            }
        }
    }
#endif
    return GameLanguage::EnUs;
}

GameLanguage resolve_game_language(GameLanguage pref) {
    return (pref == GameLanguage::Auto) ? detect_system_game_language() : pref;
}

const char* game_language_nvn_code(GameLanguage lang) {
    const GameLanguage eff = resolve_game_language(lang);
    return game_language_to_string(eff);
}

const char* target_fps_to_string(TargetFps fps) {
    switch (fps) {
        case TargetFps::Fps90: return "90";
        case TargetFps::Fps120: return "120";
        case TargetFps::Fps144: return "144";
        case TargetFps::Fps240: return "240";
        case TargetFps::Unlocked: return "unlocked";
        case TargetFps::Fps60:
        default: return "60";
    }
}

TargetFps target_fps_from_string(std::string_view s) {
    const std::string low = to_lower_ascii(trim_sv(s));
    if (low == "90") return TargetFps::Fps90;
    if (low == "120") return TargetFps::Fps120;
    if (low == "144") return TargetFps::Fps144;
    if (low == "240") return TargetFps::Fps240;
    if (low == "unlocked" || low == "sbloccato" || low == "0" || low == "off") return TargetFps::Unlocked;
    return TargetFps::Fps60;
}

LaunchCliArgs parse_launch_cli_args(int argc, const char* const* argv) {
    LaunchCliArgs out{};
    if (!argv) return out;
    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) continue;
        const std::string_view arg(argv[i]);
        if (arg == "--keep-going") out.keep_going = true;
        else if (arg == "--vr") out.vr_mode = true;
        else if (arg == "--prepare") out.prepare = true;
        else if (arg == "--no-launcher") out.no_launcher = true;
        else if (arg == "--launcher") {
            out.force_launcher = true;
            out.no_launcher = false;
        } else if (arg == "--game" && i + 1 < argc && argv[i + 1]) {
            out.extracted = std::filesystem::path(argv[++i]);
        } else if (arg.starts_with("--game=") && arg.size() > 7) {
            out.extracted = std::filesystem::path(arg.substr(7));
        } else if (arg == "--data" && i + 1 < argc && argv[i + 1]) {
            out.data_dir = std::filesystem::path(argv[++i]);
        } else if (arg.starts_with("--data=") && arg.size() > 7) {
            out.data_dir = std::filesystem::path(arg.substr(7));
        } else if (arg == "--update" && i + 1 < argc && argv[i + 1]) {
            out.update_nsp = std::filesystem::path(argv[++i]);
        } else if (arg.starts_with("--update=") && arg.size() > 9) {
            out.update_nsp = std::filesystem::path(arg.substr(9));
        } else if (arg == "--prod-keys" && i + 1 < argc && argv[i + 1]) {
            out.prod_keys = std::filesystem::path(argv[++i]);
        } else if (arg.starts_with("--prod-keys=") && arg.size() > 12) {
            out.prod_keys = std::filesystem::path(arg.substr(12));
        } else if (arg == "--title-keys" && i + 1 < argc && argv[i + 1]) {
            out.title_keys = std::filesystem::path(argv[++i]);
        } else if (arg.starts_with("--title-keys=") && arg.size() > 13) {
            out.title_keys = std::filesystem::path(arg.substr(13));
        } else if (!arg.empty()) {
            out.extracted = std::filesystem::path(arg);
        }
    }
    return out;
}

std::string serialize_host_settings(const HostSettings& s) {
    std::ostringstream oss;
    oss << "[Host]\n";
    oss << "show_fps=" << (s.show_fps ? 1 : 0) << "\n";
    oss << "audio_device_id=" << sanitize_ini_value(s.audio_device_id) << "\n";
    oss << "present_mode=" << present_mode_pref_to_string(s.present_mode) << "\n";
    oss << "target_fps=" << target_fps_to_string(s.target_fps) << "\n";
    oss << "window_mode=" << window_mode_to_string(s.window_mode) << "\n";
    oss << "resolution_scale=" << resolution_scale_to_string(s.resolution_scale) << "\n";
    oss << "anisotropy=" << anisotropy_level_to_string(s.anisotropy) << "\n";
    oss << "post_process=" << post_process_mode_to_string(s.post_process) << "\n";
    oss << "controller_style=" << controller_style_to_string(s.controller_style) << "\n";
    oss << "language=" << game_language_to_string(s.language) << "\n";
    oss << "vr_world_scale=" << format_ini_float(std::clamp(s.vr_world_scale, 4.0f, 40.0f)) << "\n";
    oss << "vr_fp_height=" << format_ini_float(std::clamp(s.vr_fp_height, 0.6f, 2.2f)) << "\n";
    oss << "vr_fp_forward=" << format_ini_float(std::clamp(s.vr_fp_forward, 0.0f, 0.8f)) << "\n";
    oss << "vr_stereo_gamma=" << format_ini_float(std::clamp(s.vr_stereo_gamma, 0.5f, 2.0f)) << "\n";
    oss << "vr_fxaa=" << (s.vr_fxaa ? 1 : 0) << "\n";
    oss << "vr_sharpening=" << (s.vr_sharpening ? 1 : 0) << "\n";
    oss << "vr_desktop_mirror=" << (s.vr_desktop_mirror ? 1 : 0) << "\n";
    oss << "vr_skip_eye1_shadows=" << (s.vr_skip_eye1_shadows ? 1 : 0) << "\n";
    oss << "vr_dynamic_res=" << (s.vr_dynamic_res ? 1 : 0) << "\n";
    return oss.str();
}

HostSettings parse_host_settings(std::string_view ini_text) {
    HostSettings out{};
    std::string section;
    bool saw_target_fps = false;
    std::size_t pos = 0;
    while (pos < ini_text.size()) {
        std::size_t end = ini_text.find('\n', pos);
        if (end == std::string_view::npos) end = ini_text.size();
        std::string_view line = ini_text.substr(pos, end - pos);
        pos = end < ini_text.size() ? end + 1 : end;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        line = trim_sv(line);
        if (line.empty() || line.front() == '#' || line.front() == ';') continue;
        if (line.front() == '[' && line.back() == ']') {
            section = to_lower_ascii(trim_sv(line.substr(1, line.size() - 2)));
            continue;
        }
        const std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) continue;
        if (!section.empty() && section != "host") continue;
        const std::string key = to_lower_ascii(trim_sv(line.substr(0, eq)));
        const std::string_view val = trim_sv(line.substr(eq + 1));
        if (key == "show_fps") out.show_fps = parse_bool(val, out.show_fps);
        else if (key == "audio_device_id") out.audio_device_id = sanitize_ini_value(val);
        else if (key == "present_mode") out.present_mode = present_mode_pref_from_string(val);
        else if (key == "target_fps") {
            out.target_fps = target_fps_from_string(val);
            saw_target_fps = true;
        } else if (key == "frame_pacing_60hz") {
            // Legacy key: "0" meant no host cap. Only applies when target_fps is absent.
            if (!saw_target_fps) out.target_fps = parse_bool(val, true) ? TargetFps::Fps60 : TargetFps::Unlocked;
        }
        else if (key == "window_mode") out.window_mode = window_mode_from_string(val);
        else if (key == "resolution_scale") out.resolution_scale = resolution_scale_from_string(val);
        else if (key == "anisotropy") out.anisotropy = anisotropy_level_from_string(val);
        else if (key == "post_process") out.post_process = post_process_mode_from_string(val);
        else if (key == "controller_style") out.controller_style = controller_style_from_string(val);
        else if (key == "language") out.language = game_language_from_string(val);
        else if (key == "vr_world_scale") out.vr_world_scale = parse_clamped_float(val, out.vr_world_scale, 4.0f, 40.0f);
        else if (key == "vr_fp_height") out.vr_fp_height = parse_clamped_float(val, out.vr_fp_height, 0.6f, 2.2f);
        else if (key == "vr_fp_forward") out.vr_fp_forward = parse_clamped_float(val, out.vr_fp_forward, 0.0f, 0.8f);
        else if (key == "vr_stereo_gamma") out.vr_stereo_gamma = parse_clamped_float(val, out.vr_stereo_gamma, 0.5f, 2.0f);
        else if (key == "vr_fxaa") out.vr_fxaa = parse_bool(val, out.vr_fxaa);
        else if (key == "vr_sharpening") out.vr_sharpening = parse_bool(val, out.vr_sharpening);
        else if (key == "vr_desktop_mirror") out.vr_desktop_mirror = parse_bool(val, out.vr_desktop_mirror);
        else if (key == "vr_skip_eye1_shadows") out.vr_skip_eye1_shadows = parse_bool(val, out.vr_skip_eye1_shadows);
        else if (key == "vr_dynamic_res") out.vr_dynamic_res = parse_bool(val, out.vr_dynamic_res);
    }
    return out;
}

namespace {
std::mutex g_data_dir_mu;
std::filesystem::path g_data_dir_override;
}  // namespace

void set_host_data_dir(const std::filesystem::path& dir) {
    {
        std::lock_guard<std::mutex> lk(g_data_dir_mu);
        g_data_dir_override = dir;
    }
    auto& gs = global_state();
    std::lock_guard<std::mutex> lk(gs.mu);
    gs.loaded = false;
    gs.initialized_fast.store(false, std::memory_order_release);
}

std::filesystem::path host_data_dir() {
    {
        std::lock_guard<std::mutex> lk(g_data_dir_mu);
        if (!g_data_dir_override.empty()) return g_data_dir_override;
    }
    if (const char* env_data = std::getenv("RECOMPLAUNCHER_DATA"); env_data && env_data[0])
        return std::filesystem::path(env_data);
    return {};
}

std::filesystem::path default_settings_path() {
    if (const char* p = std::getenv("ARMSVR_INI_PATH"); p && p[0]) return std::filesystem::path(p);
    if (const std::filesystem::path data = host_data_dir(); !data.empty()) return data / "arms_vr.ini";
    return std::filesystem::path("arms_vr.ini");
}

bool load_host_settings_from_file(const std::filesystem::path& path, HostSettings& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream buf;
    buf << in.rdbuf();
    out = parse_host_settings(buf.str());
    return true;
}

bool save_host_settings_to_file(const std::filesystem::path& path, const HostSettings& s) {
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    const std::filesystem::path tmp = path.parent_path() / (path.filename().string() + ".tmp");
    const std::string data = serialize_host_settings(s);
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.flush();
        if (!out.good()) return false;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    return true;
}

HostSettings host_settings() {
    auto& gs = global_state();
    std::lock_guard<std::mutex> lk(gs.mu);
    gs.ensure_loaded_locked();
    return gs.settings;
}

void update_host_settings(const HostSettings& s, bool save) {
    auto& gs = global_state();
    std::lock_guard<std::mutex> lk(gs.mu);
    gs.loaded = true;
    gs.settings = s;
    gs.sync_atomics_locked();
    if (save) save_host_settings_to_file(default_settings_path(), gs.settings);
}

bool host_show_fps() {
    ensure_fast_initialized();
    return global_state().show_fps.load(std::memory_order_relaxed);
}

PresentModePref host_present_mode_pref() {
    ensure_fast_initialized();
    return static_cast<PresentModePref>(global_state().present_mode.load(std::memory_order_relaxed));
}

TargetFps host_target_fps() {
    ensure_fast_initialized();
    return static_cast<TargetFps>(global_state().target_fps.load(std::memory_order_relaxed));
}

std::uint32_t host_target_fps_hz() { return static_cast<std::uint32_t>(host_target_fps()); }

WindowMode host_window_mode() {
    ensure_fast_initialized();
    return static_cast<WindowMode>(global_state().window_mode.load(std::memory_order_relaxed));
}

ResolutionScale host_resolution_scale() {
    ensure_fast_initialized();
    return static_cast<ResolutionScale>(global_state().resolution_scale.load(std::memory_order_relaxed));
}

std::uint32_t host_resolution_scale_num() {
    switch (host_resolution_scale()) {
        case ResolutionScale::X1_5: return 3u;
        case ResolutionScale::X2: return 4u;
        case ResolutionScale::X1:
        default: return 2u;
    }
}

AnisotropyLevel host_anisotropy() {
    ensure_fast_initialized();
    return static_cast<AnisotropyLevel>(global_state().anisotropy.load(std::memory_order_relaxed));
}

std::uint8_t host_anisotropy_max() {
    switch (host_anisotropy()) {
        case AnisotropyLevel::X4: return 4u;
        case AnisotropyLevel::X8: return 8u;
        case AnisotropyLevel::X16: return 16u;
        case AnisotropyLevel::Off:
        default: return 0u;
    }
}

PostProcessMode host_post_process() {
    ensure_fast_initialized();
    return static_cast<PostProcessMode>(global_state().post_process.load(std::memory_order_relaxed));
}

ControllerStyle host_controller_style() {
    ensure_fast_initialized();
    return static_cast<ControllerStyle>(global_state().controller_style.load(std::memory_order_relaxed));
}

GameLanguage host_language() {
    ensure_fast_initialized();
    return static_cast<GameLanguage>(global_state().language.load(std::memory_order_relaxed));
}

GameLanguage host_effective_language() {
    return resolve_game_language(host_language());
}

float host_vr_world_scale() {
    ensure_fast_initialized();
    return global_state().vr_world_scale.load(std::memory_order_relaxed);
}

float host_vr_fp_height() {
    ensure_fast_initialized();
    return global_state().vr_fp_height.load(std::memory_order_relaxed);
}

float host_vr_fp_forward() {
    ensure_fast_initialized();
    return global_state().vr_fp_forward.load(std::memory_order_relaxed);
}

float host_vr_stereo_gamma() {
    ensure_fast_initialized();
    return global_state().vr_stereo_gamma.load(std::memory_order_relaxed);
}

bool host_vr_fxaa() {
    ensure_fast_initialized();
    return global_state().vr_fxaa.load(std::memory_order_relaxed);
}

bool host_vr_sharpening() {
    ensure_fast_initialized();
    return global_state().vr_sharpening.load(std::memory_order_relaxed);
}

bool host_vr_desktop_mirror() {
    ensure_fast_initialized();
    return global_state().vr_desktop_mirror.load(std::memory_order_relaxed);
}

bool host_vr_skip_eye1_shadows() {
    ensure_fast_initialized();
    return global_state().vr_skip_eye1_shadows.load(std::memory_order_relaxed);
}

bool host_vr_dynamic_res() {
    ensure_fast_initialized();
    return global_state().vr_dynamic_res.load(std::memory_order_relaxed);
}

}  // namespace armsvr

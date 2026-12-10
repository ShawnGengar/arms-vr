// arms_vr <extracted dir>: loads ARMS (main.elf + romfs extracted from the user's own NSP),
// wires HLE services, the nvn shim and the VR hooks, then runs the recompiled game until it
// finishes or stops (missing HLE import, unsupported instruction, call outside the slice, fault).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <thread>
#include <filesystem>

#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <mmsystem.h>

#include "app/launcher.h"
#include "gfx/nvn/nvn_internal.h"
#include "gfx/nvn/nvn_shim.h"
#include "gfx/vk/present.h"
#include "gfx/vk/vk_context.h"
#include "runtime/desktop_input.h"
#include "runtime/guest_layout.h"
#include "runtime/host_settings.h"
#include "runtime/loader.h"
#include "runtime/nn_audio.h"
#include "runtime/nn_os_sync.h"
#include "runtime/switch_extract.h"
#include "vr/game_hooks.h"
#ifdef ARMSVR_WITH_OPENXR
#include "vr/vr_present.h"
#include "vr/xr_api.h"
#endif

using namespace armsvr;

namespace {

// Guest layout outside the image (all inside the GuestMemory reserve).
constexpr GuestAddr kTls = kGuestTls;
constexpr GuestAddr kStackTop = kGuestStackTop, kStackSize = kGuestStackSize;

GuestMemory* g_mem = nullptr;
HleTable* g_hle = nullptr;
XrRuntime* g_xr_for_exit = nullptr;
VrBridge* g_bridge_for_exit = nullptr;

// Turns host faults inside recompiled code into a report in guest terms, then exits.
LONG CALLBACK on_fault(EXCEPTION_POINTERS* e) {
    const DWORD code = e->ExceptionRecord->ExceptionCode;
    if (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_STACK_OVERFLOW &&
        code != EXCEPTION_INT_DIVIDE_BY_ZERO && code != EXCEPTION_ILLEGAL_INSTRUCTION)
        return EXCEPTION_CONTINUE_SEARCH;
    // Prevent recursive faults inside the handler itself (e.g. reading an unmapped page during diagnostics)
    // from looping until stack overflow (0xc00000fd).
    static std::atomic<bool> g_in_fault{false};
    if (g_in_fault.exchange(true, std::memory_order_acq_rel)) {
        std::fflush(stderr);
        TerminateProcess(GetCurrentProcess(), 3);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (code == EXCEPTION_ACCESS_VIOLATION && g_mem) {
        auto host = static_cast<std::uint64_t>(e->ExceptionRecord->ExceptionInformation[1]);
        auto base = reinterpret_cast<std::uint64_t>(g_mem->host(0));
        bool write = e->ExceptionRecord->ExceptionInformation[0] == 1;
        if (host >= base && host - base < GuestMemory::kSize) {
            const GuestAddr ga = host - base, thunk = ga & ~GuestAddr{3};
            log("guest memory fault: %s of unmapped guest address 0x%llx", write ? "write" : "read",
                static_cast<unsigned long long>(ga));
            if (g_hle && g_hle->is_thunk(thunk))  // the guest used an imported *data* symbol as an address
                log("  that address is the import '%s' (+%llu): it is data, not a function", g_hle->name(thunk).c_str(),
                    static_cast<unsigned long long>(ga - thunk));
        }
        else
            log("host access violation at 0x%llx", static_cast<unsigned long long>(host));
    } else {
        log("host exception 0x%lx", code);
    }
    if (const GuestContext* ctx = current_guest_context())  // the faulting thread's
        log("last guest block/call pc 0x%llx, lr 0x%llx, sp 0x%llx", static_cast<unsigned long long>(ctx->pc),
            static_cast<unsigned long long>(ctx->x[30]), static_cast<unsigned long long>(ctx->sp));
    if (const GuestContext* ctx = current_guest_context(); ctx && g_mem) {  // registers of the faulting thread (x19-x21: usually `this` and friends)
        for (int r : {0, 1, 2, 19, 20, 21}) {
            const std::uint64_t v = ctx->x[r];
            const bool readable = v >= 0x100000 && g_mem->is_readable(v, 8);
            log("  x%d = 0x%llx", r, static_cast<unsigned long long>(v));
            if (readable && (r == 19 || r == 20 || r == 0 || r == 2 || r == 21)) {
                const std::uint64_t first = g_mem->read<std::uint64_t>(v);
                if (first >= 0x0800'0000 && first < 0x0976'9000 + 0x100000) {
                    log("    [x%d] = 0x%llx (vtable; the game has no RTTI)", r, static_cast<unsigned long long>(first));
                }
            }
        }
    }
    if (const GuestContext* ctx = current_guest_context(); ctx && g_mem) {  // candidate return addresses on the faulting thread's stack
        std::string frames;
        int found = 0;
        const GuestAddr start = ctx->sp & ~GuestAddr{7};
        GuestAddr end = start + 0x1000;
        if (start >= kStackTop - kStackSize && start < kStackTop && end > kStackTop) end = kStackTop;
        for (GuestAddr a = start; a < end && found < 14 && g_mem->is_readable(a, 8); a += 8) {
            const std::uint64_t v = g_mem->read<std::uint64_t>(a);
            if (v >= 0x0800'0000 && v < 0x0976'9000 && (v & 3) == 0) {
                char b[24];
                std::snprintf(b, sizeof b, " 0x%llx", static_cast<unsigned long long>(v));
                frames += b, ++found;
            }
        }
        log("stack scan (return address candidates):%s", frames.c_str());
    }
    nvn::log_stats("fault");
    dump_guest_threads();
    std::fflush(stderr);
    TerminateProcess(GetCurrentProcess(), 3);
    return EXCEPTION_CONTINUE_SEARCH;
}

std::wstring utf8_to_wide_main(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<std::size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

std::filesystem::path pick_file_dialog(const wchar_t* title, const wchar_t* filter) {
    wchar_t buf[MAX_PATH * 4]{};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(buf));
    ofn.lpstrTitle = title;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) return std::filesystem::path(buf);
    return {};
}

ExtractResult run_extraction_with_progress_window(const std::filesystem::path& base_nsp,
                                                  const std::filesystem::path& update_nsp,
                                                  const std::filesystem::path& prod_keys,
                                                  const std::filesystem::path& title_keys,
                                                  const std::filesystem::path& out_dir) {
    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_PROGRESS_CLASS};
    InitCommonControlsEx(&icc);

    const int w = 480, h = 148;
    const int sx = (GetSystemMetrics(SM_CXSCREEN) - w) / 2;
    const int sy = (GetSystemMetrics(SM_CYSCREEN) - h) / 2;
    HWND hwnd = CreateWindowExW(WS_EX_TOPMOST, L"STATIC", L"ARMS VR - Estrazione file di gioco...",
                                WS_OVERLAPPED | WS_CAPTION | WS_VISIBLE, sx, sy, w, h, nullptr, nullptr,
                                GetModuleHandleW(nullptr), nullptr);
    HFONT font = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                             CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
    HWND lbl = CreateWindowExW(0, L"STATIC", L"Preparazione estrazione NSP...", WS_CHILD | WS_VISIBLE | SS_LEFT,
                               18, 20, w - 44, 24, hwnd, nullptr, GetModuleHandleW(nullptr), nullptr);
    HWND bar = CreateWindowExW(0, PROGRESS_CLASSW, nullptr, WS_CHILD | WS_VISIBLE | PBS_SMOOTH, 18, 56, w - 44, 24,
                               hwnd, nullptr, GetModuleHandleW(nullptr), nullptr);
    SendMessageW(lbl, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
    SendMessageW(bar, PBM_SETRANGE, 0, MAKELPARAM(0, 1000));
    UpdateWindow(hwnd);

    std::mutex mu;
    float prog = 0.0f;
    std::string status = "Avvio estrazione...";
    std::atomic<bool> done{false};
    ExtractResult result{};

    std::thread worker([&]() {
        result = extract_arms_nsp(base_nsp, update_nsp, prod_keys, title_keys, out_dir,
                                  [&](float p, const std::string& msg) {
                                      std::lock_guard<std::mutex> lk(mu);
                                      prog = p;
                                      status = msg;
                                  });
        done.store(true, std::memory_order_release);
    });

    while (!done.load(std::memory_order_acquire)) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        float p_copy = 0.0f;
        std::string s_copy;
        {
            std::lock_guard<std::mutex> lk(mu);
            p_copy = prog;
            s_copy = status;
        }
        SendMessageW(bar, PBM_SETPOS, static_cast<WPARAM>(std::clamp<int>(static_cast<int>(p_copy * 1000.0f), 0, 1000)), 0);
        SetWindowTextW(lbl, utf8_to_wide_main(s_copy).c_str());
        Sleep(30);
    }
    worker.join();
    if (hwnd) DestroyWindow(hwnd);
    if (font) DeleteObject(font);
    return result;
}

int run_prepare_mode(const LaunchCliArgs& cli) {
    const std::filesystem::path data_dir = host_data_dir();
    const std::filesystem::path target_dir = data_dir.empty() ? std::filesystem::path("extracted") : (data_dir / "game");
    const std::filesystem::path marker = target_dir / ".prepared_v1";
    const std::filesystem::path src_ptr = target_dir / ".source_path";

    // Already prepared?
    if (std::filesystem::is_regular_file(marker)) {
        if (has_extracted_game_files(target_dir)) {
            std::printf("progress 1 Already built\n");
            std::fflush(stdout);
            return 0;
        }
        if (std::filesystem::is_regular_file(src_ptr)) {
            std::ifstream in(src_ptr);
            std::string p;
            std::getline(in, p);
            if (!p.empty() && has_extracted_game_files(std::filesystem::path(utf8_to_wide_main(p)))) {
                std::printf("progress 1 Already built\n");
                std::fflush(stdout);
                return 0;
            }
        }
    }

    // Case 1: player selected an already-extracted folder
    if (std::filesystem::is_directory(cli.extracted) && has_extracted_game_files(cli.extracted)) {
        std::error_code ec;
        std::filesystem::create_directories(target_dir, ec);
        {
            const std::u8string u8 = cli.extracted.u8string();
            std::ofstream sp(src_ptr, std::ios::binary | std::ios::trunc);
            sp.write(reinterpret_cast<const char*>(u8.data()), static_cast<std::streamsize>(u8.size()));
            sp.put('\n');
        }
        {
            std::ofstream mk(marker, std::ios::binary | std::ios::trunc);
            mk << "arms-vr-v1\n";
        }
        std::printf("progress 1 Already built\n");
        std::fflush(stdout);
        return 0;
    }

    // Case 2: unextracted NSP (single base NSP + --update + --prod-keys, or folder containing NSPs)
    std::filesystem::path base_nsp = cli.extracted;
    std::filesystem::path update_nsp = cli.update_nsp;
    std::filesystem::path prod_keys = cli.prod_keys.empty() ? find_prod_keys(cli.extracted.parent_path()) : cli.prod_keys;
    std::filesystem::path title_keys = cli.title_keys;

    if (std::filesystem::is_directory(cli.extracted)) {
        if (auto det = detect_nsp_pair_in_dir(cli.extracted, prod_keys, title_keys)) {
            base_nsp = det->base_nsp;
            update_nsp = det->update_nsp;
            prod_keys = det->prod_keys;
            title_keys = det->title_keys;
        }
    }

    const ExtractResult res = extract_arms_nsp(
        base_nsp, update_nsp, prod_keys, title_keys, target_dir,
        [](float p, const std::string& msg) {
            std::printf("progress %.2f %s\n", static_cast<double>(p), msg.c_str());
            std::fflush(stdout);
        });
    if (!res.ok) {
        if (!res.wrong_input_id.empty()) {
            std::printf("wrong-input %s %s\n", res.wrong_input_id.c_str(), res.error.c_str());
        } else {
            std::fprintf(stderr, "%s\n", res.error.c_str());
        }
        std::fflush(stdout);
        std::fflush(stderr);
        return 1;
    }
    return 0;
}

std::filesystem::path resolve_or_extract_game_dir(const LaunchCliArgs& cli) {
    std::filesystem::path extracted = cli.extracted;
    const std::filesystem::path data_dir = host_data_dir();
    const std::filesystem::path prepared_dir = data_dir.empty() ? std::filesystem::path() : (data_dir / "game");

    // 1. Already extracted at the requested path
    if (has_extracted_game_files(extracted)) return extracted;

    // 2. Prepared in {data}/game (via RecompLauncher --prepare)
    if (!prepared_dir.empty()) {
        if (has_extracted_game_files(prepared_dir)) return prepared_dir;
        const auto src_ptr = prepared_dir / ".source_path";
        if (std::filesystem::is_regular_file(src_ptr)) {
            std::ifstream in(src_ptr);
            std::string p;
            std::getline(in, p);
            if (!p.empty() && has_extracted_game_files(std::filesystem::path(utf8_to_wide_main(p))))
                return std::filesystem::path(utf8_to_wide_main(p));
        }
    }

    // 3. Auto-detect unextracted NSPs (passed directly or sitting in extracted/ or nsp/)
    const std::filesystem::path out_dir =
        !prepared_dir.empty() ? prepared_dir : (std::filesystem::is_regular_file(extracted) ? std::filesystem::path("extracted") : extracted);

    std::filesystem::path base_nsp, update_nsp, prod_keys = cli.prod_keys, title_keys = cli.title_keys;
    if (std::filesystem::is_regular_file(extracted)) {
        base_nsp = extracted;
        update_nsp = cli.update_nsp;
        if (prod_keys.empty()) prod_keys = find_prod_keys(extracted.parent_path());
        if (update_nsp.empty()) {
            if (auto det = detect_nsp_pair_in_dir(extracted.parent_path(), prod_keys, title_keys)) {
                base_nsp = det->base_nsp;
                update_nsp = det->update_nsp;
                prod_keys = det->prod_keys;
                title_keys = det->title_keys;
            }
        }
    } else if (auto det = detect_nsp_pair_in_dir(extracted, prod_keys, title_keys)) {
        base_nsp = det->base_nsp;
        update_nsp = det->update_nsp;
        prod_keys = det->prod_keys;
        title_keys = det->title_keys;
    }

    // 4. If nothing found yet and interactive launcher is enabled, offer file pickers to extract NSPs
    if ((base_nsp.empty() || update_nsp.empty() || prod_keys.empty()) && !cli.no_launcher) {
        const int ans = MessageBoxW(
            nullptr,
            L"File di gioco estratti di ARMS (v5.4.1) non trovati.\n\n"
            L"Vuoi selezionare i file NSP non estratti (ARMS Base + Update v5.4.1) e prod.keys "
            L"per estrarli automaticamente ora?",
            L"ARMS VR - Estrazione automatica", MB_YESNO | MB_ICONQUESTION);
        if (ans == IDYES) {
            if (base_nsp.empty())
                base_nsp = pick_file_dialog(L"Seleziona ARMS Base (.nsp)", L"Nintendo Switch NSP (*.nsp)\0*.nsp\0Tutti i file (*.*)\0*.*\0");
            if (!base_nsp.empty() && update_nsp.empty())
                update_nsp = pick_file_dialog(L"Seleziona ARMS Update v5.4.1 (.nsp)", L"Nintendo Switch NSP (*.nsp)\0*.nsp\0Tutti i file (*.*)\0*.*\0");
            if (!base_nsp.empty() && !update_nsp.empty() && prod_keys.empty())
                prod_keys = find_prod_keys(base_nsp.parent_path());
            if (!base_nsp.empty() && !update_nsp.empty() && prod_keys.empty())
                prod_keys = pick_file_dialog(L"Seleziona prod.keys della tua Switch", L"Switch Keys (*.keys)\0*.keys\0Tutti i file (*.*)\0*.*\0");
        }
    }

    if (!base_nsp.empty() && !update_nsp.empty() && !prod_keys.empty()) {
        ExtractResult res{};
        if (!cli.no_launcher) {
            res = run_extraction_with_progress_window(base_nsp, update_nsp, prod_keys, title_keys, out_dir);
        } else {
            res = extract_arms_nsp(base_nsp, update_nsp, prod_keys, title_keys, out_dir,
                                   [](float p, const std::string& msg) {
                                       log("extract [%.0f%%] %s", static_cast<double>(p * 100.0f), msg.c_str());
                                   });
        }
        if (res.ok) return out_dir;
        log("NSP extraction failed: %s", res.error.c_str());
        if (!cli.no_launcher) {
            const std::wstring msg = L"Estrazione NSP fallita:\n\n" + utf8_to_wide_main(res.error);
            MessageBoxW(nullptr, msg.c_str(), L"ARMS VR - Errore estrazione", MB_OK | MB_ICONERROR);
        }
    }
    return extracted;
}

}  // namespace

int main(int argc, char** argv) {
    struct TimerResGuard {
        TimerResGuard() {
            timeBeginPeriod(1);
            // Disable Windows 11 EcoQoS / timer-resolution throttling so high-res frame pacing
            // and guest vsync waits never suffer 10-15 ms wake overshoots.
            struct PowerThrottlingState {
                ULONG Version;
                ULONG ControlMask;
                ULONG StateMask;
            };
            constexpr ULONG kExecSpeed = 0x1;
            constexpr ULONG kIgnoreTimerRes = 0x4;
            PowerThrottlingState pts{1, kExecSpeed | kIgnoreTimerRes, 0};
            using SetProcInfoFn = BOOL(WINAPI*)(HANDLE, int, LPVOID, DWORD);
            if (auto fn = reinterpret_cast<SetProcInfoFn>(
                    GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetProcessInformation"))) {
                fn(GetCurrentProcess(), 4 /* ProcessPowerThrottling */, &pts, sizeof(pts));
            }
        }
        ~TimerResGuard() { timeEndPeriod(1); }
    } timer_res_guard;
    LaunchCliArgs cli = parse_launch_cli_args(argc, argv);
    if (!cli.data_dir.empty()) set_host_data_dir(cli.data_dir);
    if (cli.prepare) return run_prepare_mode(cli);
    if (!cli.force_launcher) {
        if (const char* env_nl = std::getenv("ARMSVR_NO_LAUNCHER"); env_nl && env_nl[0] == '1')
            cli.no_launcher = true;
        if (const char* env_rl = std::getenv("RECOMPLAUNCHER"); env_rl && env_rl[0] == '1')
            cli.no_launcher = true;
    }

    std::filesystem::path extracted = cli.extracted;
    const bool keep_going = cli.keep_going;  // survey mode: log every unimplemented import (returns 0) instead of stopping at the first
    bool vr_mode = cli.vr_mode;              // --vr: enable OpenXR stereo + motion controllers; default is 16:9 desktop mode

    if (!cli.no_launcher) {
#ifdef ARMSVR_WITH_OPENXR
        constexpr bool kOpenXrCompiled = true;
        const std::string xr_runtime_name = xr::detect_openxr_runtime_name();
#else
        constexpr bool kOpenXrCompiled = false;
        const std::string xr_runtime_name;
#endif
        const LauncherResult lr = run_launcher_dialog({vr_mode, kOpenXrCompiled, xr_runtime_name, extracted.string()});
        if (lr.action == LauncherAction::Cancel) return 0;
        update_host_settings(lr.settings, true);
        audio::set_preferred_output_device(lr.settings.audio_device_id);
        vr_mode = (lr.action == LauncherAction::LaunchVr);
    } else {
        (void)host_settings();
    }

    extracted = resolve_or_extract_game_dir(cli);

    GuestMemory mem;
    HleTable hle;
    register_nn_os(hle);
    register_nn_mem(hle);
    register_nn_err(hle);
    register_libc(hle);
    register_printf(hle);
    register_nn_ldn(hle);
    register_nn_time(hle);
    register_nn_oe(hle);
    register_nn_diag(hle);
    register_nn_fs(hle, (extracted / "romfs").string());
    register_nn_hid(hle);
    register_nn_neutral(hle);
    register_nn_audio(hle);
    register_nn_util(hle);
    register_nn_swkbd(hle);
    register_nn_account(hle);
    register_nn_nifm(hle);
    register_nn_os_sync(hle);
    register_nn_os_thread(hle);
    register_nvn(hle);

    std::string error;
    const auto main_bin_path = resolve_main_binary_path(extracted);
    const auto sdk_bin_path = resolve_sdk_binary_path(extracted);
    const auto romfs_path = extracted / "romfs";
    auto img = load_main_elf(main_bin_path, mem, hle, error, sdk_bin_path);
    if (!img || !std::filesystem::is_directory(romfs_path)) {
        if (!img) {
            log("cannot load main binary (%s): %s", main_bin_path.string().c_str(), error.c_str());
        } else {
            log("missing romfs directory: %s", romfs_path.string().c_str());
        }
        if (!cli.no_launcher) {
            const std::wstring msg =
                L"File di gioco di ARMS (v5.4.1) non trovati!\n\n"
                L"Puoi:\n"
                L"  1) Copiare ARMS Base (.nsp) + Update v5.4.1 (.nsp) + prod.keys in extracted\\\n"
                L"     (verranno estratti automaticamente al primo avvio), oppure\n"
                L"  2) Inserire i file gia' estratti in extracted\\exefs\\ e extracted\\romfs\\.\n\n"
                L"Consulta LEGGIMI.txt per le istruzioni complete.";
            MessageBoxW(nullptr, msg.c_str(), L"ARMS VR - File di gioco mancanti", MB_OK | MB_ICONWARNING);
        }
        return 1;
    }
    log("main.elf at 0x%llx-0x%llx: %zu RELATIVE + %zu symbol relocations, %zu imports still unimplemented, %zu static constructors",
        static_cast<unsigned long long>(img->base), static_cast<unsigned long long>(img->end), img->relative_relocs,
        img->symbol_relocs, img->imports_unimplemented, img->init_array.size());

    std::unique_ptr<XrRuntime> xr;
#ifdef ARMSVR_WITH_OPENXR
    if (vr_mode) {
        xr = create_openxr();
        if (!xr) log("--vr requested, but no OpenXR HMD/runtime is ready; falling back to desktop 16:9");
    }
#else
    if (vr_mode) log("--vr requested, but built without ARMSVR_WITH_OPENXR; falling back to desktop 16:9");
#endif
    if (!xr) xr = create_null_xr();
    log("VR runtime: %s", xr->name());

    Dispatcher dispatcher(mem, hle, recompiled_functions());
    VrBridge bridge;
    bridge.xr = xr.get();
#ifdef ARMSVR_WITH_OPENXR
    if (xr->is_openxr()) {
        nn_hid_set_vr_active(true);
        // Render internal NVN 3D targets at 1.25x (2400x1350 at 1080p) by default in VR: ~31% fewer pixels
        // than 1.5x (2880x1620) to stay comfortably under the 11.11 ms 90 Hz stereo GPU budget in heavy combat
        // while staying crisp on Quest 3 (overridable via ARMSVR_VR_RES_SCALE, e.g. 1.0, 1.25, 1.5, 2.0).
        std::uint32_t vr_scale_q = 5u;
        if (const char* e = std::getenv("ARMSVR_VR_RES_SCALE"); e && e[0]) {
            char* end = nullptr;
            const float f = std::strtof(e, &end);
            if (end != e && std::isfinite(f)) {
                vr_scale_q = static_cast<std::uint32_t>(std::clamp<int>(static_cast<int>(std::lround(f * 4.0f)), 4, 12));
            }
        }
        nvn::set_vr_res_scale_q(vr_scale_q);
        log("VR resolution: internal NVN scale = %.2fx (%ux%u @ 1080p, q=%u/4)", static_cast<double>(vr_scale_q) * 0.25,
            (1920u * vr_scale_q + 2u) / 4u, (1080u * vr_scale_q + 2u) / 4u, vr_scale_q);
        vk::set_present_target_factory([xr_ptr = xr.get(), bridge_ptr = &bridge](
                                           vk::Context& ctx, std::uint32_t w, std::uint32_t h, std::string& err)
                                           -> std::unique_ptr<vk::PresentTarget> {
            auto vr_target = std::make_unique<VrPresentTarget>(xr_ptr, bridge_ptr);
            if (!vr_target->create(ctx, w, h, err)) return nullptr;
            return vr_target;
        });
    } else {
        nn_hid_set_vr_active(false);
        nvn::set_vr_res_scale_q(0u);
        vk::set_present_target_factory({});
    }
#endif
    install_vr_hooks(dispatcher, bridge);
    log("recompiled functions linked: %zu", recompiled_functions().size());
    if (recompiled_functions().empty()) {
        log("no recompiled code: run src/tools/recomp/recomp.py (docs/architecture.md section 2).");
        return 0;
    }

    // Guest main thread: TLS block (TPIDRRO_EL0) and stack, then the SDK start sequence:
    // nninitStartup, static constructors (.init_array), nnMain.
    if (!mem.commit(kTls, 0x1000) || !mem.commit(kStackTop - kStackSize, kStackSize) || !mem.commit(kGuestMainThread, 0x1000))
        return 1;
    GuestContext ctx;
    ctx.sp = kStackTop;
    ctx.tpidrro_el0 = kTls;
    set_current_guest_context(&ctx);
    guest_thread_enter();
    g_mem = &mem;
    g_hle = &hle;
    g_xr_for_exit = xr.get();
    g_bridge_for_exit = &bridge;
    AddVectoredExceptionHandler(1, on_fault);
    hle.stop_on_unimplemented = !keep_going;
    if (const char* p = std::getenv("ARMSVR_TRACE_HLE")) hle.trace_prefix = p;

    // Other guest threads may still run: cleanly shut down OpenXR + save pipeline cache, then terminate
    // without running unsafe DllMain/C++ static destructors against live background threads.
    set_exit_hook([](const char* why) {
        if (g_bridge_for_exit) g_bridge_for_exit->abort_stereo_wait();
        vk::context().save_pipeline_cache();
        nvn::log_stats(why);
        if (g_xr_for_exit && g_xr_for_exit->is_openxr()) g_xr_for_exit->shutdown();
    });
    if (const char* secs = std::getenv("ARMSVR_STATS_SECS"))  // diagnostics: print the nvn counters every N seconds
        std::thread([n = std::max(1, std::atoi(secs))] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(n));
                nvn::log_stats("tick");
                dump_guest_threads();
            }
        }).detach();
    const auto finish = [](int code) {
        run_exit_hook(code ? "guest stopped" : "exit");
        std::fflush(nullptr);
        TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
    };
    std::size_t ctors_done = 0;
    auto run = [&](GuestAddr fn) {
        ctx.x[30] = 0;
        ctx.pc = fn;
        dispatcher.call(fn, ctx);
    };
    try {
        run(img->exports.at("nninitStartup"));
        log("nninitStartup returned");
        for (GuestAddr ctor : img->init_array) {
            run(ctor);
            ++ctors_done;
        }
        log("all %zu static constructors returned", ctors_done);
        run(img->exports.at("nnMain"));
        log("nnMain returned");
    } catch (const GuestStop& s) {
        log("guest stopped: %s", s.reason.c_str());
        log("  pc 0x%llx, lr 0x%llx, sp 0x%llx; static constructors completed: %zu/%zu",
            static_cast<unsigned long long>(s.pc ? s.pc : ctx.pc), static_cast<unsigned long long>(ctx.x[30]),
            static_cast<unsigned long long>(ctx.sp), ctors_done, img->init_array.size());
        finish(2);
    }
    finish(0);
}

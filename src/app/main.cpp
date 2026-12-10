// arms_vr <extracted dir>: loads ARMS (main.elf + romfs extracted from the user's own NSP),
// wires HLE services, the nvn shim and the VR hooks, then runs the recompiled game until it
// finishes or stops (missing HLE import, unsupported instruction, call outside the slice, fault).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <filesystem>

#include <windows.h>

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

}  // namespace

int main(int argc, char** argv) {
    LaunchCliArgs cli = parse_launch_cli_args(argc, argv);
    if (!cli.data_dir.empty()) set_host_data_dir(cli.data_dir);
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
    const auto main_elf_path = extracted / "exefs" / "main.elf";
    const auto sdk_elf_path = extracted / "exefs" / "sdk.elf";
    const auto romfs_path = extracted / "romfs";
    auto img = load_main_elf(main_elf_path, mem, hle, error, sdk_elf_path);
    if (!img || !std::filesystem::is_directory(romfs_path)) {
        if (!img) {
            log("cannot load main.elf: %s", error.c_str());
        } else {
            log("missing romfs directory: %s", romfs_path.string().c_str());
        }
        if (!cli.no_launcher) {
            const std::wstring msg =
                L"File di gioco di ARMS (v5.4.1) non trovati!\n\n"
                L"Per motivi di copyright questa build non include i file del gioco.\n"
                L"Estrai la tua copia legittima di ARMS (base + update v5.4.1) e copia i file in:\n\n"
                L"  extracted\\exefs\\main.elf\n"
                L"  extracted\\exefs\\sdk.elf\n"
                L"  extracted\\romfs\\...\n\n"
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

#include <cmath>
#include <filesystem>

#include "app/launcher_i18n.h"
#include "gfx/nvn/nvn_shim.h"
#include "runtime/desktop_input.h"
#include "runtime/dispatch.h"
#include "runtime/host_settings.h"
#include "runtime/icon_remap.h"
#include "runtime/loader.h"
#include "runtime/nn_audio.h"
#include "runtime/nn_fs.h"
#include "tests/check.h"

using namespace armsvr;

static void memory_and_hle_thunks() {
    GuestMemory mem;
    CHECK(mem.commit(0x1000, 0x1000));
    mem.write<std::uint64_t>(0x1000, 0x1122334455667788ull);
    CHECK(mem.read<std::uint64_t>(0x1000) == 0x1122334455667788ull);
    std::memcpy(mem.host(0x1100), "rom:/x", 7);
    CHECK(mem.read_cstr(0x1100) == "rom:/x");
    CHECK(!mem.commit(GuestMemory::kSize - 4, 8));

    HleTable hle;
    GuestAddr a = hle.add("f", [](GuestContext& c, GuestMemory&) { c.x[0] = 42; });
    CHECK(hle.add("f", [](GuestContext& c, GuestMemory&) { c.x[0] = 7; }) == a);  // same name, same thunk
    GuestAddr u = hle.resolve("missing");
    CHECK(hle.is_thunk(a) && hle.is_thunk(u) && !hle.implemented(u));

    Dispatcher d(mem, hle);
    GuestContext ctx;
    d.call(a, ctx);
    CHECK(ctx.x[0] == 7);
    ctx.x[0] = 99;
    d.call(u, ctx);  // unimplemented: logs once, returns 0
    CHECK(ctx.x[0] == 0);
    d.set_override(a, [](GuestContext& c, GuestMemory&) { c.x[0] = 1; });
    d.call(a, ctx);
    CHECK(ctx.x[0] == 1);
    d.call_original(a, ctx);
    CHECK(ctx.x[0] == 7);
}

static void rom_paths_cannot_escape() {
    const std::filesystem::path root = "C:/romfs";
    CHECK(resolve_rom_path(root, "rom", "rom:/System/Font/a.bin") == root / "System/Font/a.bin");
    CHECK(!resolve_rom_path(root, "rom", "rom:/../secret"));
    CHECK(!resolve_rom_path(root, "rom", "rom:/a/../../x"));
    CHECK(!resolve_rom_path(root, "rom", "save:/x"));
    CHECK(!resolve_rom_path(root, "rom", "rom:/C:/Windows"));
    CHECK(!resolve_rom_path(root, "", "rom:/x"));
    // the game writes "content://dir/file": extra slashes are the same path, never an absolute one
    CHECK(resolve_rom_path(root, "content", "content://System/a.bin") == root / "System/a.bin");
    CHECK(resolve_rom_path(root, "content", "content:///System/a.bin") == root / "System/a.bin");
    CHECK(!resolve_rom_path(root, "content", "content://../secret"));
    CHECK(!resolve_rom_path(root, "content", "content://C:/Windows"));
}

static void standard_allocator_frees_and_coalesces() {
    GuestMemory mem;
    CHECK(mem.commit(0x10000, 0x10000));
    HleTable hle;
    register_nn_mem(hle);
    Dispatcher d(mem, hle);
    auto call = [&](const char* name, std::uint64_t a, std::uint64_t b = 0, std::uint64_t c = 0) {
        GuestContext ctx;
        ctx.x[0] = a, ctx.x[1] = b, ctx.x[2] = c;
        d.call(hle.find(name), ctx);
        return ctx.x[0];
    };
    constexpr GuestAddr kObj = 0x1000;
    const char* kAlloc = "_ZN2nn3mem17StandardAllocator8AllocateEm";
    const char* kFree = "_ZN2nn3mem17StandardAllocator4FreeEPv";
    const char* kFreeSize = "_ZNK2nn3mem17StandardAllocator16GetTotalFreeSizeEv";
    call("_ZN2nn3mem17StandardAllocator10InitializeEPvm", kObj, 0x10000, 0x10000);
    const auto p1 = call(kAlloc, kObj, 0x4000), p2 = call(kAlloc, kObj, 0x4000), p3 = call(kAlloc, kObj, 0x4000);
    CHECK(p1 && p2 && p3 && p1 != p2 && p2 != p3);
    CHECK(call(kFreeSize, kObj) == 0x10000 - 3 * 0x4000);
    CHECK(call(kAlloc, kObj, 0x8000) == 0);  // only 0x4000 + 0x4000 left, not contiguous in one block of 0x8000
    call(kFree, kObj, p2), call(kFree, kObj, p1), call(kFree, kObj, p3);  // freed out of order: all blocks merge
    CHECK(call(kFreeSize, kObj) == 0x10000);
    CHECK(call(kAlloc, kObj, 0x10000) == 0x10000);  // the whole region again, as one block
    call(kFree, kObj, 0x10000);
    call(kFree, kObj, 0x10000);  // a double free is ignored
    CHECK(call(kFreeSize, kObj) == 0x10000);
}

static void prefix_handlers_answer_unregistered_imports() {
    HleTable hle;
    hle.add("_ZN2nn5audio5KnownEv", [](GuestContext& c, GuestMemory&) { c.x[0] = 1; });
    hle.add_prefix("_ZN2nn5audio", [](GuestContext& c, GuestMemory&, const std::string& name) { c.x[0] = name.size(); });
    const GuestAddr known = hle.resolve("_ZN2nn5audio5KnownEv"), other = hle.resolve("_ZN2nn5audio3FooEv"), none = hle.resolve("_ZN2nn2fs3BarEv");
    CHECK(hle.implemented(known) && hle.implemented(other) && !hle.implemented(none));
    GuestMemory mem;
    GuestContext ctx;
    hle.call(known, ctx, mem);
    CHECK(ctx.x[0] == 1);  // an explicit registration wins over the prefix
    hle.call(other, ctx, mem);
    CHECK(ctx.x[0] == std::string("_ZN2nn5audio3FooEv").size());
}

static void nvn_procs_table() {
    CHECK(nvn_procs().size() == 477);
    HleTable hle;
    register_nvn(hle);
    CHECK(hle.find("nvnQueuePresentTexture") != 0);
    CHECK(hle.implemented(hle.find("nvnDeviceGetProcAddress")));
    CHECK(hle.implemented(hle.find("nvnWindowSetCrop")));
    CHECK(hle.implemented(hle.find("nvnWindowGetCrop")));
}

static void loads_main_elf_if_present() {
    if (!std::filesystem::exists(ARMSVR_MAIN_ELF)) {
        std::printf("main.elf not found, loader test skipped\n");
        return;
    }
    GuestMemory mem;
    HleTable hle;
    register_nn_os(hle);
    std::string err;
    auto img = load_main_elf(ARMSVR_MAIN_ELF, mem, hle, err);
    CHECK(img.has_value());
    if (!img) return std::fprintf(stderr, "%s\n", err.c_str()), void();
    CHECK(img->relative_relocs > 1000);
    CHECK(img->exports.count("nnMain") == 1);
    // A GOT cell of an implemented import now holds its thunk.
    CHECK(img->symbol_relocs > 0);
    CHECK(hle.implemented(hle.find("_ZN2nn2os13GetSystemTickEv")));
}

static void desktop_input_and_hid_npad() {
    desktop_input_set_xinput_enabled(false);
    desktop_input_clear_keys();
    for (const std::uint32_t vk : std::initializer_list<std::uint32_t>{'W', 'D', 'J', 'Q', 'E', 0x20u /* VK_SPACE */,
                                                                     0x26u /* VK_UP */, '1', '3', 'U', 'I', 0x08u /* VK_BACK */})
        desktop_input_key(vk, true);
    const DesktopPadState s = desktop_input_keyboard_state();
    const std::uint64_t expected = hid::kBtnA | hid::kBtnB | hid::kBtnX | hid::kBtnY | hid::kBtnL | hid::kBtnR |
                                   hid::kBtnZL | hid::kBtnZR | hid::kBtnPlus | hid::kBtnUp |
                                   hid::kBtnStickLRight | hid::kBtnStickLUp;
    CHECK((s.buttons & expected) == expected);
    CHECK(s.lx > 20000 && s.lx < 25000);
    CHECK(s.ly > 20000 && s.ly < 25000);

    desktop_input_clear_keys();
    const DesktopPadState cleared = desktop_input_keyboard_state();
    CHECK(cleared.buttons == 0 && cleared.lx == 0 && cleared.ly == 0 && cleared.rx == 0 && cleared.ry == 0);

    GuestMemory mem;
    CHECK(mem.commit(0x10000, 0x1000));
    HleTable hle;
    register_nn_hid(hle);
    Dispatcher d(mem, hle);

    constexpr GuestAddr kId = 0x10000, kOut = 0x10100;
    mem.write<std::uint32_t>(kId, 0);
    GuestContext ctx;
    ctx.x[0] = kId;
    d.call(hle.find("_ZN2nn3hid15GetNpadStyleSetERKj"), ctx);
    CHECK(ctx.x[0] == 1);  // Pro Controller (FullKey)

    mem.write<std::uint32_t>(kId, 0x20);
    ctx.x[0] = kId;
    d.call(hle.find("_ZN2nn3hid15GetNpadStyleSetERKj"), ctx);
    CHECK(ctx.x[0] == 0);

    desktop_input_key('J', true);
    desktop_input_key('W', true);
    mem.write<std::uint32_t>(kId, 0);
    ctx.x[0] = kOut;
    ctx.x[1] = 16;
    ctx.x[2] = kId;
    d.call(hle.find("_ZN2nn3hid13GetNpadStatesEPNS0_16NpadFullKeyStateEiRKj"), ctx);
    CHECK(ctx.x[0] == 16);
    CHECK(mem.read<std::int64_t>(kOut + 0x00) == mem.read<std::int64_t>(kOut + 0x28) + 1);
    CHECK((mem.read<std::uint64_t>(kOut + 0x08) & hid::kBtnA) != 0);
    CHECK(mem.read<std::int32_t>(kOut + 0x14) == hid::kStickMax);
    CHECK(mem.read<std::uint32_t>(kOut + 0x20) == 3u);
    desktop_input_clear_keys();

    constexpr GuestAddr kVib = 0x10400;
    ctx.x[0] = kVib;
    d.call(hle.find("_ZNK2nn3hid15VibrationPlayer9IsPlayingEv"), ctx);
    CHECK(ctx.x[0] == 0);
    ctx.x[0] = kVib;
    d.call(hle.find("_ZNK2nn3hid15VibrationPlayer6IsLoopEv"), ctx);
    CHECK(ctx.x[0] == 0);
    ctx.x[0] = kVib;
    d.call(hle.find("_ZNK2nn3hid15VibrationPlayer8IsLoadedEv"), ctx);
    CHECK(ctx.x[0] == 0);
    ctx.x[0] = kVib;
    ctx.x[1] = 0x10000;
    ctx.x[2] = 64;
    d.call(hle.find("_ZN2nn3hid15VibrationPlayer4LoadEPKvm"), ctx);
    CHECK(ctx.x[0] == 0);
    ctx.x[0] = kVib;
    d.call(hle.find("_ZNK2nn3hid15VibrationPlayer8IsLoadedEv"), ctx);
    CHECK(ctx.x[0] == 1);
    ctx.x[0] = kVib;
    d.call(hle.find("_ZN2nn3hid15VibrationPlayer6UnloadEv"), ctx);
    ctx.x[0] = kVib;
    d.call(hle.find("_ZNK2nn3hid15VibrationPlayer8IsLoadedEv"), ctx);
    CHECK(ctx.x[0] == 0);

    // Vibration* constructors must overwrite stale free-list pointers at +0x0 with a callable guest vtable.
    constexpr GuestAddr kConn = 0x10500;
    mem.write<std::uint64_t>(kConn + 0x00, 0x207637a00ull);
    mem.write<std::uint64_t>(kConn + 0x08, 0xdeadbeefull);
    ctx.x[0] = kConn;
    d.call(hle.find("_ZN2nn3hid23VibrationNodeConnectionC1Ev"), ctx);
    const GuestAddr vptr = mem.read<std::uint64_t>(kConn);
    CHECK(vptr != 0 && vptr != 0x207637a00ull && mem.read<std::uint64_t>(kConn + 0x08) == 0);
    CHECK(hle.implemented(mem.read<std::uint64_t>(vptr)));
    CHECK(hle.implemented(mem.read<std::uint64_t>(vptr + 8)));
    ctx.x[0] = kConn;
    d.call(mem.read<std::uint64_t>(vptr), ctx);
    ctx.x[0] = kConn;
    d.call(mem.read<std::uint64_t>(vptr + 8), ctx);

    constexpr GuestAddr kTgt = 0x10580, kMix = 0x10600, kWrt = 0x10680;
    mem.write<std::uint64_t>(kTgt, 0x1111ull);
    mem.write<std::uint64_t>(kTgt + 8, 0x2222ull);
    ctx.x[0] = kTgt;
    d.call(hle.find("_ZN2nn3hid15VibrationTargetC1Ev"), ctx);
    CHECK(mem.read<std::uint64_t>(kTgt) == vptr && mem.read<std::uint64_t>(kTgt + 8) == 0);

    mem.write<std::uint64_t>(kMix, 0x3333ull);
    ctx.x[0] = kMix;
    d.call(hle.find("_ZN2nn3hid14VibrationMixerC2Ev"), ctx);
    CHECK(mem.read<std::uint64_t>(kMix) == vptr);

    mem.write<std::uint64_t>(kWrt, 0x4444ull);
    ctx.x[0] = kWrt;
    d.call(hle.find("_ZN2nn3hid15VibrationWriterC1Ev"), ctx);
    CHECK(mem.read<std::uint64_t>(kWrt) == vptr);

    ctx.x[0] = kVib;
    ctx.x[1] = 0x10000;
    ctx.x[2] = 64;
    d.call(hle.find("_ZN2nn3hid15VibrationPlayer4LoadEPKvm"), ctx);
    CHECK(ctx.x[0] == 0);
    mem.write<std::uint64_t>(kVib, 0x5555ull);
    ctx.x[0] = kVib;
    d.call(hle.find("_ZN2nn3hid15VibrationPlayerC2Ev"), ctx);
    CHECK(mem.read<std::uint64_t>(kVib) == vptr);
    ctx.x[0] = kVib;
    d.call(hle.find("_ZNK2nn3hid15VibrationPlayer8IsLoadedEv"), ctx);
    CHECK(ctx.x[0] == 0);

    // ShowControllerSupport must clear stale stack garbage and return playerCount = 1 (+0) and selectedId = 0 (+4).
    constexpr GuestAddr kSupOut = 0x10700;
    mem.write<std::uint64_t>(kSupOut, 0xdeadbeefcafebabeull);
    ctx.x[0] = kSupOut;
    ctx.x[1] = 0x10780;
    d.call(hle.find("_ZN2nn3hid21ShowControllerSupportEPNS0_27ControllerSupportResultInfoERKNS0_20ControllerSupportArgE"), ctx);
    CHECK(ctx.x[0] == 0);
    CHECK(mem.read<std::int8_t>(kSupOut + 0) == 1 && mem.read<std::uint32_t>(kSupOut + 4) == 0u);
    desktop_input_set_xinput_enabled(true);
}

static void audio_memory_pool_and_account_async_event() {
    GuestMemory mem;
    CHECK(mem.commit(0x10000, 0x1000));
    HleTable hle;
    register_nn_audio(hle);
    register_nn_os_sync(hle);
    register_nn_account(hle);
    Dispatcher d(mem, hle);
    GuestContext ctx;

    constexpr GuestAddr kCfg = 0x10100, kPool = 0x10200, kAsync = 0x10300, kSysEv = 0x10380;
    ctx.x[0] = kCfg, ctx.x[1] = kPool, ctx.x[2] = 0x200000, ctx.x[3] = 0x10000;
    d.call(hle.resolve("_ZN2nn5audio17AcquireMemoryPoolEPKNS0_19AudioRendererConfigEPNS0_14MemoryPoolTypeEPvm"), ctx);
    CHECK(ctx.x[0] == 1);
    ctx.x[0] = kPool;
    d.call(hle.resolve("_ZN2nn5audio18GetMemoryPoolStateEPKNS0_14MemoryPoolTypeE"), ctx);
    CHECK(ctx.x[0] == 3);  // Detached = 3

    ctx.x[0] = kPool;
    d.call(hle.resolve("_ZN2nn5audio23RequestAttachMemoryPoolEPNS0_14MemoryPoolTypeE"), ctx);
    CHECK(ctx.x[0] == 1);
    ctx.x[0] = kPool;
    d.call(hle.resolve("_ZN2nn5audio18GetMemoryPoolStateEPKNS0_14MemoryPoolTypeE"), ctx);
    CHECK(ctx.x[0] == 1);  // Attached = 1

    ctx.x[0] = kPool;
    d.call(hle.resolve("_ZN2nn5audio23RequestDetachMemoryPoolEPNS0_14MemoryPoolTypeE"), ctx);
    CHECK(ctx.x[0] == 1);
    ctx.x[0] = kPool;
    d.call(hle.resolve("_ZN2nn5audio18GetMemoryPoolStateEPKNS0_14MemoryPoolTypeE"), ctx);
    CHECK(ctx.x[0] == 3);  // Detached = 3 (confirmed by CMP W0, #3 in shard_055.cpp)

    ctx.x[0] = kAsync, ctx.x[1] = kSysEv;
    d.call(hle.find("_ZN2nn7account12AsyncContext14GetSystemEventEPNS_2os11SystemEventE"), ctx);
    CHECK(ctx.x[0] == 0);
    ctx.x[0] = kSysEv;
    d.call(hle.find("_ZN2nn2os18TryWaitSystemEventEPNS0_15SystemEventTypeE"), ctx);
    CHECK(ctx.x[0] == 1);
}

static void audio_dsp_mixer_and_out_tests() {
    audio::set_wasapi_enabled(false);
    audio::reset_audio_state_for_test();

    // 1. GC/DSP-ADPCM frame decoding (header scale/pred, sign extension, history propagation).
    {
        std::int16_t coeffs[16]{};
        coeffs[0] = 0;
        coeffs[1] = 0;     // predictor 0
        coeffs[2] = 2048;  // predictor 1: +1.0 * yn1
        coeffs[3] = 0;
        audio::AdpcmState st{};
        std::uint8_t f0[8]{};
        f0[0] = 0x02;  // pred 0, shift 2 (scale 4)
        f0[1] = 0x1F;  // nibbles +1, -1 -> ((+4<<11)+1024)>>11 = +4, ((-4<<11)+1024)>>11 = -4
        f0[2] = 0x20;  // +8, 0
        std::int16_t out0[14]{};
        audio::decode_adpcm_frame(f0, coeffs, st, out0);
        CHECK(out0[0] == 4 && out0[1] == -4 && out0[2] == 8 && out0[3] == 0);
        CHECK(st.yn1 == 0 && st.yn2 == 0);

        std::uint8_t f1[8]{};
        f0[1] = 0x70;
        std::int16_t tmp[14]{};
        audio::AdpcmState st2{};
        audio::decode_adpcm_frame(f0, coeffs, st2, tmp);  // ends at 0
        // Set non-zero last sample and check pred 1 holds it across nibbles.
        st2 = {1000, 500};
        f1[0] = 0x10;  // pred 1, shift 0
        std::int16_t out1[14]{};
        audio::decode_adpcm_frame(f1, coeffs, st2, out1);
        CHECK(out1[0] == 1000 && out1[1] == 1000);
    }

    // 2. Biquad Q14 filter and runaway guard.
    {
        audio::BiquadFilter bq;
        bq.enabled = true;
        bq.b0 = 0.5f;
        CHECK(std::fabs(bq.process(1.0f) - 0.5f) < 1e-4f);
        bq.a0 = 100000.f;  // unstable runaway must reset state rather than emitting NaN/Inf
        const float r = bq.process(1.0f);
        CHECK(std::isfinite(r));
    }

    // 3. StereoRingBuffer push/pop, underrun fade/zero, and latency-cap trim.
    {
        audio::StereoRingBuffer rb;
        std::vector<float> in(1000 * 2, 0.f);
        for (std::size_t i = 0; i < 1000; ++i) {
            in[i * 2] = 0.5f;
            in[i * 2 + 1] = -0.25f;
        }
        rb.push(in.data(), 1000);
        CHECK(rb.available() == 1000);
        std::vector<float> out(600 * 2, 0.f);
        CHECK(rb.pop(out.data(), 600) == 600);
        CHECK(std::fabs(out[0] - 0.5f) < 1e-5f && std::fabs(out[1] + 0.25f) < 1e-5f);
        CHECK(rb.available() == 400);

        // Push above high-water (400 + 3500 = 3900 > 3600): trims back to 1440 frames.
        std::vector<float> bulk(3500 * 2, 0.2f);
        rb.push(bulk.data(), 3500);
        CHECK(rb.available() == audio::StereoRingBuffer::kTrimTargetFrames);

        std::vector<float> drain(2000 * 2, 99.f);
        const std::size_t popped = rb.pop(drain.data(), 2000);
        CHECK(popped == audio::StereoRingBuffer::kTrimTargetFrames);
        CHECK(rb.available() == 0);
        // After at most 16 fade frames on underrun, remainder is exact 0.0f.
        CHECK(drain[(popped + 16) * 2] == 0.f && drain[1999 * 2 + 1] == 0.f);
    }

    // 4. Full AudioRenderer HLE mix graph (PCM16 + ADPCM -> SubMix -> FinalMix -> DeviceSink) & AudioOut.
    {
        GuestMemory mem;
        CHECK(mem.commit(0x10000, 0x20000));
        HleTable hle;
        register_nn_audio(hle);
        register_nn_os_sync(hle);
        Dispatcher d(mem, hle);
        GuestContext ctx;

        constexpr GuestAddr kCfg = 0x10000, kHandle = 0x10100, kEv = 0x10120, kParam = 0x10140, kWork = 0x10200;
        constexpr GuestAddr kFin = 0x10300, kSub = 0x10340, kSink = 0x10380, kSinkIn = 0x103c0;
        constexpr GuestAddr kVoice1 = 0x10400, kVoice2 = 0x10480, kWb1 = 0x10500, kWb2 = 0x10540;
        constexpr GuestAddr kPcm1 = 0x11000, kAdpcm2 = 0x12000, kCoef2 = 0x12400;

        mem.write<std::int32_t>(kParam, 48000);
        mem.write<std::int32_t>(kParam + 4, 240);
        ctx.x[0] = kHandle, ctx.x[1] = kEv, ctx.x[2] = kParam, ctx.x[3] = kWork, ctx.x[4] = 0x10000;
        d.call(hle.resolve("_ZN2nn5audio17OpenAudioRendererEPNS0_19AudioRendererHandleEPNS_2os11SystemEventERKNS0_22AudioRendererParameterEPvm"), ctx);
        CHECK(mem.read<std::uint64_t>(kHandle) == 1);

        ctx.x[0] = kCfg, ctx.x[1] = kFin, ctx.x[2] = 6;
        d.call(hle.resolve("_ZN2nn5audio15AcquireFinalMixEPNS0_19AudioRendererConfigEPNS0_12FinalMixTypeEi"), ctx);
        CHECK(ctx.x[0] == 1);

        mem.write<std::int8_t>(kSinkIn, 0);
        mem.write<std::int8_t>(kSinkIn + 1, 1);
        ctx.x[0] = kCfg, ctx.x[1] = kSink, ctx.x[2] = kFin, ctx.x[3] = kSinkIn, ctx.x[4] = 2, ctx.x[5] = 0;
        d.call(hle.resolve("_ZN2nn5audio13AddDeviceSinkEPNS0_19AudioRendererConfigEPNS0_14DeviceSinkTypeEPNS0_12FinalMixTypeEPKaiPKc"), ctx);

        ctx.x[0] = kCfg, ctx.x[1] = kSub, ctx.x[2] = 48000, ctx.x[3] = 24;
        d.call(hle.resolve("_ZN2nn5audio13AcquireSubMixEPNS0_19AudioRendererConfigEPNS0_10SubMixTypeEii"), ctx);
        CHECK(ctx.x[0] == 1);

        ctx.x[0] = kCfg, ctx.x[1] = kSub, ctx.x[2] = kFin;
        d.call(hle.resolve("_ZN2nn5audio20SetSubMixDestinationEPNS0_19AudioRendererConfigEPNS0_10SubMixTypeEPNS0_12FinalMixTypeE"), ctx);

        ctx.x[0] = kSub, ctx.x[1] = kFin, ctx.x[2] = 0, ctx.x[3] = 0;
        ctx.set_s(0, 1.0f);
        d.call(hle.resolve("_ZN2nn5audio18SetSubMixMixVolumeEPNS0_10SubMixTypeEPNS0_12FinalMixTypeEfii"), ctx);
        ctx.x[0] = kSub, ctx.x[1] = kFin, ctx.x[2] = 1, ctx.x[3] = 1;
        ctx.set_s(0, 1.0f);
        d.call(hle.resolve("_ZN2nn5audio18SetSubMixMixVolumeEPNS0_10SubMixTypeEPNS0_12FinalMixTypeEfii"), ctx);

        ctx.x[0] = 1;
        d.call(hle.resolve("_ZN2nn5audio18StartAudioRendererENS0_19AudioRendererHandleE"), ctx);

        // Voice 1: PCM16 mono @ 48 kHz, 240 samples of +0.5 (16384), panned L=0.5 / R=0.25.
        for (int i = 0; i < 240; ++i) mem.write<std::int16_t>(kPcm1 + i * 2, 16384);
        ctx.x[0] = kCfg, ctx.x[1] = kVoice1, ctx.x[2] = 48000, ctx.x[3] = 1, ctx.x[4] = 2, ctx.x[5] = 128, ctx.x[6] = 0, ctx.x[7] = 0;
        d.call(hle.resolve("_ZN2nn5audio16AcquireVoiceSlotEPNS0_19AudioRendererConfigEPNS0_9VoiceTypeEiiNS0_12SampleFormatEiPKvm"), ctx);
        CHECK(ctx.x[0] == 1);

        ctx.x[0] = kCfg, ctx.x[1] = kVoice1, ctx.x[2] = kSub;
        d.call(hle.resolve("_ZN2nn5audio19SetVoiceDestinationEPNS0_19AudioRendererConfigEPNS0_9VoiceTypeEPNS0_10SubMixTypeE"), ctx);
        ctx.x[0] = kVoice1, ctx.x[1] = kSub, ctx.x[2] = 0, ctx.x[3] = 0;
        ctx.set_s(0, 0.5f);
        d.call(hle.resolve("_ZN2nn5audio17SetVoiceMixVolumeEPNS0_9VoiceTypeEPNS0_10SubMixTypeEfii"), ctx);
        ctx.x[0] = kVoice1, ctx.x[1] = kSub, ctx.x[2] = 0, ctx.x[3] = 1;
        ctx.set_s(0, 0.25f);
        d.call(hle.resolve("_ZN2nn5audio17SetVoiceMixVolumeEPNS0_9VoiceTypeEPNS0_10SubMixTypeEfii"), ctx);

        mem.write<std::uint64_t>(kWb1 + 0x00, kPcm1);
        mem.write<std::uint64_t>(kWb1 + 0x08, 240 * 2);
        mem.write<std::int32_t>(kWb1 + 0x10, 0);
        mem.write<std::int32_t>(kWb1 + 0x14, 240);
        mem.write<std::uint8_t>(kWb1 + 0x18, 0);  // non-looping
        ctx.x[0] = kVoice1, ctx.x[1] = kWb1;
        d.call(hle.resolve("_ZN2nn5audio16AppendWaveBufferEPNS0_9VoiceTypeEPKNS0_10WaveBufferE"), ctx);
        ctx.x[0] = kVoice1, ctx.x[1] = 0;  // Started
        d.call(hle.resolve("_ZN2nn5audio17SetVoicePlayStateEPNS0_9VoiceTypeENS1_9PlayStateE"), ctx);

        ctx.x[0] = 1, ctx.x[1] = kCfg;
        d.call(hle.resolve("_ZN2nn5audio26RequestUpdateAudioRendererENS0_19AudioRendererHandleEPKNS0_19AudioRendererConfigE"), ctx);

        std::vector<float> mixed(240 * 2, 0.f);
        CHECK(audio::pop_output_for_test(mixed.data(), 240) == 240);
        CHECK(std::fabs(mixed[10 * 2] - 0.25f) < 1e-3f && std::fabs(mixed[10 * 2 + 1] - 0.125f) < 1e-3f);

        ctx.x[0] = kVoice1;
        d.call(hle.resolve("_ZN2nn5audio25GetVoicePlayedSampleCountEPKNS0_9VoiceTypeE"), ctx);
        CHECK(ctx.x[0] == 240);
        ctx.x[0] = kVoice1;
        d.call(hle.resolve("_ZN2nn5audio21GetReleasedWaveBufferEPNS0_9VoiceTypeE"), ctx);
        CHECK(ctx.x[0] == kWb1);

        // Voice 2: looping ADPCM voice continues across multiple ticks without releasing WaveBuffer.
        std::memset(mem.host(kCoef2), 0, 32);
        std::memset(mem.host(kAdpcm2), 0, 16);
        mem.write<std::uint8_t>(kAdpcm2 + 0, 0x06);  // shift 6 -> non-zero PCM
        mem.write<std::uint8_t>(kAdpcm2 + 1, 0x33);
        ctx.x[0] = kCfg, ctx.x[1] = kVoice2, ctx.x[2] = 48000, ctx.x[3] = 1, ctx.x[4] = 6, ctx.x[5] = 128, ctx.x[6] = kCoef2, ctx.x[7] = 32;
        d.call(hle.resolve("_ZN2nn5audio16AcquireVoiceSlotEPNS0_19AudioRendererConfigEPNS0_9VoiceTypeEiiNS0_12SampleFormatEiPKvm"), ctx);
        ctx.x[0] = kCfg, ctx.x[1] = kVoice2, ctx.x[2] = kSub;
        d.call(hle.resolve("_ZN2nn5audio19SetVoiceDestinationEPNS0_19AudioRendererConfigEPNS0_9VoiceTypeEPNS0_10SubMixTypeE"), ctx);
        ctx.x[0] = kVoice2, ctx.x[1] = kSub, ctx.x[2] = 0, ctx.x[3] = 0;
        ctx.set_s(0, 1.0f);
        d.call(hle.resolve("_ZN2nn5audio17SetVoiceMixVolumeEPNS0_9VoiceTypeEPNS0_10SubMixTypeEfii"), ctx);

        mem.write<std::uint64_t>(kWb2 + 0x00, kAdpcm2);
        mem.write<std::uint64_t>(kWb2 + 0x08, 16);
        mem.write<std::int32_t>(kWb2 + 0x10, 0);
        mem.write<std::int32_t>(kWb2 + 0x14, 14);
        mem.write<std::uint8_t>(kWb2 + 0x18, 1);  // looping
        ctx.x[0] = kVoice2, ctx.x[1] = kWb2;
        d.call(hle.resolve("_ZN2nn5audio16AppendWaveBufferEPNS0_9VoiceTypeEPKNS0_10WaveBufferE"), ctx);
        ctx.x[0] = kVoice2, ctx.x[1] = 0;
        d.call(hle.resolve("_ZN2nn5audio17SetVoicePlayStateEPNS0_9VoiceTypeENS1_9PlayStateE"), ctx);

        for (int t = 0; t < 2; ++t) {
            ctx.x[0] = 1, ctx.x[1] = kCfg;
            d.call(hle.resolve("_ZN2nn5audio26RequestUpdateAudioRendererENS0_19AudioRendererHandleEPKNS0_19AudioRendererConfigE"), ctx);
        }
        std::vector<float> adpcm_out(480 * 2, 0.f);
        CHECK(audio::pop_output_for_test(adpcm_out.data(), 480) == 480);
        bool any_nonzero = false;
        for (float s : adpcm_out)
            if (std::fabs(s) > 1e-4f) any_nonzero = true;
        CHECK(any_nonzero);
        ctx.x[0] = kVoice2;
        d.call(hle.resolve("_ZN2nn5audio21GetReleasedWaveBufferEPNS0_9VoiceTypeE"), ctx);
        CHECK(ctx.x[0] == 0);

        // AudioOut PCM16 buffer push & release.
        audio::reset_audio_state_for_test();
        constexpr GuestAddr kAOut = 0x13000, kAOutBuf = 0x13100, kAOutPcm = 0x13200;
        for (int i = 0; i < 16; ++i) {
            mem.write<std::int16_t>(kAOutPcm + i * 4 + 0, 16384);
            mem.write<std::int16_t>(kAOutPcm + i * 4 + 2, -16384);
        }
        ctx.x[0] = kAOutBuf, ctx.x[1] = kAOutPcm, ctx.x[2] = 64, ctx.x[3] = 64;
        d.call(hle.resolve("_ZN2nn5audio21SetAudioOutBufferInfoEPNS0_14AudioOutBufferEPvmm"), ctx);
        ctx.x[0] = kAOut, ctx.x[1] = kAOutBuf;
        d.call(hle.resolve("_ZN2nn5audio20AppendAudioOutBufferEPNS0_8AudioOutEPNS0_14AudioOutBufferE"), ctx);
        std::vector<float> out_pcm(16 * 2, 0.f);
        CHECK(audio::pop_output_for_test(out_pcm.data(), 16) == 16);
        CHECK(std::fabs(out_pcm[0] - 0.5f) < 1e-3f && std::fabs(out_pcm[1] + 0.5f) < 1e-3f);
        ctx.x[0] = kAOut;
        d.call(hle.resolve("_ZN2nn5audio25GetReleasedAudioOutBufferEPNS0_8AudioOutE"), ctx);
        CHECK(ctx.x[0] == kAOutBuf);
    }

    audio::reset_audio_state_for_test();
    audio::set_wasapi_enabled(true);
}

static void host_settings_ini_and_audio_pref_tests() {
    HostSettings def{};
    CHECK(!def.show_fps && def.audio_device_id.empty() && def.present_mode == PresentModePref::Auto &&
          def.target_fps == TargetFps::Fps60 && def.window_mode == WindowMode::Windowed &&
          def.resolution_scale == ResolutionScale::X1 && def.anisotropy == AnisotropyLevel::Off &&
          def.post_process == PostProcessMode::Off &&
          std::fabs(def.vr_world_scale - 12.5f) < 1e-4f && std::fabs(def.vr_fp_height - 1.43f) < 1e-4f &&
          std::fabs(def.vr_fp_forward - 0.33f) < 1e-4f && std::fabs(def.vr_stereo_gamma - 1.12f) < 1e-4f &&
          def.vr_fxaa && def.vr_sharpening && def.vr_desktop_mirror && def.vr_skip_eye1_shadows &&
          !def.vr_dynamic_res);

    HostSettings custom{};
    custom.show_fps = true;
    custom.audio_device_id = "{0.0.0.00000000}.{12345678-9abc-def0-1234-56789abcdef0}";
    custom.present_mode = PresentModePref::Fifo;
    custom.target_fps = TargetFps::Fps144;
    custom.window_mode = WindowMode::Borderless;
    custom.resolution_scale = ResolutionScale::X1_5;
    custom.anisotropy = AnisotropyLevel::X16;
    custom.post_process = PostProcessMode::Fsr1;
    custom.controller_style = ControllerStyle::XboxQuest3;
    custom.vr_world_scale = 18.5f;
    custom.vr_fp_height = 1.45f;
    custom.vr_fp_forward = 0.22f;
    custom.vr_stereo_gamma = 1.05f;
    custom.vr_fxaa = false;
    custom.vr_sharpening = false;
    custom.vr_desktop_mirror = false;
    custom.vr_skip_eye1_shadows = false;
    custom.vr_dynamic_res = true;
    const std::string ini = serialize_host_settings(custom);
    const HostSettings parsed = parse_host_settings(ini);
    CHECK(parsed == custom);

    const HostSettings messy = parse_host_settings(
        "; comment line\r\n"
        "[Other]\r\n"
        "show_fps = 1\r\n"
        "[Host]\r\n"
        "  show_fps = true \r\n"
        "  present_mode = MAILBOX\r\n"
        "  frame_pacing_60hz = yes\r\n"
        "  audio_device_id =  {dev-42} \r\n"
        "  window_mode = borderless_fullscreen\r\n"
        "  resolution_scale = 4K\r\n"
        "  anisotropy = 8\r\n"
        "  post_process = FXAA\r\n"
        "# ignored\r\n");
    CHECK(messy.show_fps && messy.present_mode == PresentModePref::Mailbox && messy.target_fps == TargetFps::Fps60 &&
          messy.audio_device_id == "{dev-42}" && messy.window_mode == WindowMode::Borderless &&
          messy.resolution_scale == ResolutionScale::X2 && messy.anisotropy == AnisotropyLevel::X8 &&
          messy.post_process == PostProcessMode::Fxaa);

    // Target FPS values round-trip; legacy frame_pacing_60hz maps to 60/unlocked but never overrides target_fps.
    for (TargetFps f : {TargetFps::Fps60, TargetFps::Fps90, TargetFps::Fps120, TargetFps::Fps144, TargetFps::Fps240,
                        TargetFps::Unlocked})
        CHECK(target_fps_from_string(target_fps_to_string(f)) == f);
    CHECK(parse_host_settings("[Host]\nframe_pacing_60hz=0\n").target_fps == TargetFps::Unlocked);
    CHECK(parse_host_settings("[Host]\nframe_pacing_60hz=1\n").target_fps == TargetFps::Fps60);
    CHECK(parse_host_settings("[Host]\ntarget_fps=240\nframe_pacing_60hz=0\n").target_fps == TargetFps::Fps240);
    CHECK(parse_host_settings("[Host]\ntarget_fps=sbloccato\n").target_fps == TargetFps::Unlocked);
    CHECK(parse_host_settings("[Host]\ntarget_fps=bogus\n").target_fps == TargetFps::Fps60);

    // Backward-compatibility: legacy 4-key INI keeps new fields at safe defaults.
    const HostSettings legacy = parse_host_settings("[Host]\nshow_fps=1\npresent_mode=fifo\n");
    CHECK(legacy.show_fps && legacy.present_mode == PresentModePref::Fifo &&
          legacy.window_mode == WindowMode::Windowed && legacy.resolution_scale == ResolutionScale::X1 &&
          legacy.anisotropy == AnisotropyLevel::Off && legacy.post_process == PostProcessMode::Off &&
          legacy.vr_fxaa && legacy.vr_sharpening && legacy.vr_desktop_mirror && legacy.vr_skip_eye1_shadows &&
          !legacy.vr_dynamic_res);

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "arms_vr_settings_unit_test.ini";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    CHECK(save_host_settings_to_file(tmp, custom));
    HostSettings loaded{};
    CHECK(load_host_settings_from_file(tmp, loaded));
    CHECK(loaded == custom);
    std::filesystem::remove(tmp, ec);

    // Lock-free fast-path accessors reflect updates without touching disk.
    const HostSettings saved_mem = host_settings();
    update_host_settings(custom, false);
    CHECK(host_window_mode() == WindowMode::Borderless && host_resolution_scale() == ResolutionScale::X1_5 &&
          host_resolution_scale_num() == 3u && host_anisotropy() == AnisotropyLevel::X16 &&
          host_anisotropy_max() == 16u && host_post_process() == PostProcessMode::Fsr1 &&
          host_target_fps() == TargetFps::Fps144 && host_target_fps_hz() == 144u &&
          std::fabs(host_vr_world_scale() - 18.5f) < 1e-4f && std::fabs(host_vr_fp_height() - 1.45f) < 1e-4f &&
          std::fabs(host_vr_fp_forward() - 0.22f) < 1e-4f && std::fabs(host_vr_stereo_gamma() - 1.05f) < 1e-4f &&
          !host_vr_fxaa() && !host_vr_sharpening() && !host_vr_desktop_mirror() && !host_vr_skip_eye1_shadows() &&
          host_vr_dynamic_res());
    update_host_settings(saved_mem, false);

    // Out-of-range VR tuning values in INI clamp cleanly.
    const HostSettings clamped_vr = parse_host_settings(
        "[Host]\nvr_world_scale=999\nvr_fp_height=-5\nvr_fp_forward=3.0\nvr_stereo_gamma=0.1\n");
    CHECK(std::fabs(clamped_vr.vr_world_scale - 40.0f) < 1e-4f && std::fabs(clamped_vr.vr_fp_height - 0.6f) < 1e-4f &&
          std::fabs(clamped_vr.vr_fp_forward - 0.8f) < 1e-4f && std::fabs(clamped_vr.vr_stereo_gamma - 0.5f) < 1e-4f);

    // CLI parsing for launcher flags.
    {
        const char* argv1[] = {"arms_vr.exe", "--no-launcher", "--vr", "custom_dir"};
        const LaunchCliArgs c1 = parse_launch_cli_args(4, argv1);
        CHECK(c1.no_launcher && c1.vr_mode && !c1.keep_going && c1.extracted == "custom_dir");

        const char* argv2[] = {"arms_vr.exe", "--no-launcher", "--launcher", "--keep-going"};
        const LaunchCliArgs c2 = parse_launch_cli_args(4, argv2);
        CHECK(!c2.no_launcher && c2.force_launcher && c2.keep_going && !c2.vr_mode && c2.extracted == "extracted");

        const char* argv3[] = {"arms_vr.exe", "--game", "D:/ARMS_extracted", "--data", "D:/recompdata", "--no-launcher"};
        const LaunchCliArgs c3 = parse_launch_cli_args(6, argv3);
        CHECK(c3.no_launcher && c3.extracted == "D:/ARMS_extracted" && c3.data_dir == "D:/recompdata");

        const char* argv4[] = {"arms_vr.exe", "--game=E:/arms", "--data=E:/data"};
        const LaunchCliArgs c4 = parse_launch_cli_args(3, argv4);
        CHECK(c4.extracted == "E:/arms" && c4.data_dir == "E:/data");

        set_host_data_dir("recompdata_test");
        CHECK(host_data_dir() == "recompdata_test");
        CHECK(default_settings_path() == (std::filesystem::path("recompdata_test") / "arms_vr.ini"));
        set_host_data_dir({});
        CHECK(default_settings_path() == std::filesystem::path("arms_vr.ini"));
    }

    // Preferred audio device state works cleanly with WASAPI disabled (no hardware opened in test).
    audio::set_wasapi_enabled(false);
    const std::string orig = audio::preferred_output_device();
    audio::set_preferred_output_device("{test-endpoint}");
    CHECK(audio::preferred_output_device() == "{test-endpoint}");
    audio::set_preferred_output_device(orig);
    audio::set_wasapi_enabled(true);
}

static void controller_style_and_bffnt_icon_remap_tests() {
    // 1. ControllerStyle string/index/INI round-trips and aliases.
    for (ControllerStyle cs : {ControllerStyle::Auto, ControllerStyle::Nintendo, ControllerStyle::XboxQuest3,
                               ControllerStyle::PlayStation}) {
        CHECK(controller_style_from_string(controller_style_to_string(cs)) == cs);
        CHECK(controller_style_from_index(controller_style_index(cs)) == cs);
    }
    CHECK(controller_style_from_string("quest3") == ControllerStyle::XboxQuest3);
    CHECK(controller_style_from_string("Switch") == ControllerStyle::Nintendo);
    CHECK(controller_style_from_string("dualsense") == ControllerStyle::PlayStation);
    CHECK(controller_style_from_string("unknown") == ControllerStyle::Auto);

    CHECK(resolve_controller_style(ControllerStyle::Auto, true, false) == ControllerStyle::XboxQuest3);
    CHECK(resolve_controller_style(ControllerStyle::Auto, false, true) == ControllerStyle::XboxQuest3);
    CHECK(resolve_controller_style(ControllerStyle::Auto, false, false) == ControllerStyle::Nintendo);
    CHECK(resolve_controller_style(ControllerStyle::Nintendo, true, true) == ControllerStyle::Nintendo);

    const HostSettings legacy_no_cs = parse_host_settings("[Host]\nshow_fps=1\n");
    CHECK(legacy_no_cs.controller_style == ControllerStyle::Auto);
    CHECK(parse_host_settings("[Host]\ncontroller_style=playstation\n").controller_style == ControllerStyle::PlayStation);

    const HostSettings saved = host_settings();
    HostSettings test_cs = saved;
    test_cs.controller_style = ControllerStyle::PlayStation;
    update_host_settings(test_cs, false);
    CHECK(host_controller_style() == ControllerStyle::PlayStation);
    update_host_settings(saved, false);

    // 2. XInput face-button mapping differs appropriately between Nintendo physical vs Xbox/Quest 3 vs PlayStation.
    // 0x1000 = XInput A, 0x2000 = B, 0x4000 = X, 0x8000 = Y
    CHECK(map_xinput_face_buttons(0x1000, ControllerStyle::Nintendo) == hid::kBtnB);
    CHECK(map_xinput_face_buttons(0x2000, ControllerStyle::Nintendo) == hid::kBtnA);
    CHECK(map_xinput_face_buttons(0x1000, ControllerStyle::XboxQuest3) == hid::kBtnA);
    CHECK(map_xinput_face_buttons(0x2000, ControllerStyle::XboxQuest3) == hid::kBtnB);
    CHECK(map_xinput_face_buttons(0x4000, ControllerStyle::XboxQuest3) == hid::kBtnX);
    CHECK(map_xinput_face_buttons(0x8000, ControllerStyle::XboxQuest3) == hid::kBtnY);
    CHECK(map_xinput_face_buttons(0x1000, ControllerStyle::PlayStation) == hid::kBtnA);
    CHECK(map_xinput_face_buttons(0x2000, ControllerStyle::PlayStation) == hid::kBtnB);

    // 3. Atlas-safe BFFNT CMAP remap: swaps E0A0<->E0A1 and E0A2<->E0A3 without altering TGLP texture bytes.
    std::vector<std::uint8_t> bffnt(0x80, 0xAA);
    auto wr16 = [&](std::size_t off, std::uint16_t v) { std::memcpy(bffnt.data() + off, &v, 2); };
    auto wr32 = [&](std::size_t off, std::uint32_t v) { std::memcpy(bffnt.data() + off, &v, 4); };
    auto rd16 = [&](std::size_t off) {
        std::uint16_t v{};
        std::memcpy(&v, bffnt.data() + off, 2);
        return v;
    };

    // FFNT header (0x14 bytes)
    std::memcpy(bffnt.data() + 0x00, "FFNT", 4);
    wr16(0x04, 0xFEFF);
    wr16(0x06, 0x0014);
    wr32(0x08, 0x04010000);
    wr32(0x0C, 0x00000080);
    wr16(0x10, 3);
    wr16(0x12, 0);

    // FINF block at 0x14 (0x20 bytes)
    std::memcpy(bffnt.data() + 0x14, "FINF", 4);
    wr32(0x18, 0x20);
    wr32(0x14 + 0x18, 0x3C + 8);  // first CMAP data offset = 0x44

    // CMAP v4 table block at 0x3C (0x20 bytes covering U+E0A0..U+E0A3)
    std::memcpy(bffnt.data() + 0x3C, "CMAP", 4);
    wr32(0x40, 0x20);
    wr32(0x44, 0xE0A0u);
    wr32(0x48, 0xE0A3u);
    wr16(0x4C, 1u);     // method 1: table
    wr16(0x4E, 0u);
    wr32(0x50, 0u);     // next_cmap = 0
    wr16(0x54, 10u);    // E0A0 (A) -> glyph 10
    wr16(0x56, 20u);    // E0A1 (B) -> glyph 20
    wr16(0x58, 30u);    // E0A2 (X) -> glyph 30
    wr16(0x5A, 40u);    // E0A3 (Y) -> glyph 40

    // Simulated TGLP atlas bytes at 0x5C..0x7F filled with 0xAA (must remain untouched).
    std::memcpy(bffnt.data() + 0x5C, "TGLP", 4);

    const IconRemapResult r0 = remap_bffnt_button_icons(bffnt.data(), bffnt.size(), false);
    CHECK(r0.matched_bffnt && r0.pairs_swapped == 0);
    CHECK(rd16(0x54) == 10u && rd16(0x56) == 20u);

    const IconRemapResult r1 = remap_bffnt_button_icons(bffnt.data(), bffnt.size(), true);
    CHECK(r1.matched_bffnt && r1.pairs_swapped == 2);
    CHECK(rd16(0x54) == 20u && rd16(0x56) == 10u && rd16(0x58) == 40u && rd16(0x5A) == 30u);
    for (std::size_t off = 0x60; off < bffnt.size(); ++off) CHECK(bffnt[off] == 0xAAu);

    // Invalid / truncated buffers safely do nothing.
    std::uint8_t bad[8]{};
    CHECK(!remap_bffnt_button_icons(bad, sizeof(bad), true).matched_bffnt);
}

static void game_language_and_launcher_i18n_tests() {
    // 1. Round-trip all 14 kGameLanguageChoices (Auto + 13 game languages).
    for (int i = 0; i < 14; ++i) {
        const GameLanguage lang = kGameLanguageChoices[i];
        CHECK(game_language_index(lang) == i);
        CHECK(game_language_from_index(i) == lang);
        const char* s = game_language_to_string(lang);
        CHECK(s && s[0] != '\0');
        CHECK(game_language_from_string(s) == lang);
    }

    // 2. Alias parsing (regional tags, underscores, case variations, unknown fallback).
    CHECK(game_language_from_string("en-GB") == GameLanguage::EnUs);
    CHECK(game_language_from_string("en_US") == GameLanguage::EnUs);
    CHECK(game_language_from_string("es-MX") == GameLanguage::Es419);
    CHECK(game_language_from_string("es-ES") == GameLanguage::Es);
    CHECK(game_language_from_string("fr-CA") == GameLanguage::FrCa);
    CHECK(game_language_from_string("fr-FR") == GameLanguage::Fr);
    CHECK(game_language_from_string("zh-Hant-TW") == GameLanguage::ZhTw);
    CHECK(game_language_from_string("zh-HK") == GameLanguage::ZhTw);
    CHECK(game_language_from_string("zh-Hans-CN") == GameLanguage::ZhCn);
    CHECK(game_language_from_string("zh-SG") == GameLanguage::ZhCn);
    CHECK(game_language_from_string("ja-JP") == GameLanguage::Ja);
    CHECK(game_language_from_string("unknown") == GameLanguage::Auto);

    // 3. INI serialize/parse round-trip and legacy default to Auto.
    CHECK(parse_host_settings("[Host]\nshow_fps=1\n").language == GameLanguage::Auto);
    for (int i = 0; i < 14; ++i) {
        HostSettings s;
        s.language = kGameLanguageChoices[i];
        const std::string ini = serialize_host_settings(s);
        const HostSettings back = parse_host_settings(ini);
        CHECK(back.language == kGameLanguageChoices[i]);
    }

    // 4. nn::oe::GetDesiredLanguage() HLE matches nn::settings::LanguageCode::Make(...) for all 13 languages.
    const HostSettings saved = host_settings();
    GuestMemory mem;
    HleTable hle;
    register_nn_oe(hle);
    const GuestAddr get_lang = hle.find("_ZN2nn2oe18GetDesiredLanguageEv");
    CHECK(get_lang != 0);
    auto pack8 = [](const char* s) {
        std::uint64_t v = 0;
        for (int i = 0; i < 8 && s[i]; ++i) v |= static_cast<std::uint64_t>(static_cast<unsigned char>(s[i])) << (8 * i);
        return v;
    };
    for (int i = 1; i < 14; ++i) {
        const GameLanguage lang = kGameLanguageChoices[i];
        HostSettings s = saved;
        s.language = lang;
        update_host_settings(s, false);
        CHECK(host_language() == lang);
        CHECK(host_effective_language() == lang);
        GuestContext ctx;
        hle.call(get_lang, ctx, mem);
        CHECK(ctx.x[0] == pack8(game_language_nvn_code(lang)));
    }
    update_host_settings(saved, false);

    // 5. launcher_strings(lang) and launcher_ui_font_face(lang) are non-null/non-empty across all 14 values.
    for (int i = 0; i < 14; ++i) {
        const GameLanguage lang = kGameLanguageChoices[i];
        const LauncherStrings& t = launcher_strings(lang);
        CHECK(t.window_title && t.window_title[0]);
        CHECK(t.header_subtitle && t.header_subtitle[0]);
        CHECK(t.tab_video && t.tab_video[0]);
        CHECK(t.tab_vr && t.tab_vr[0]);
        CHECK(t.tab_audio_controls && t.tab_audio_controls[0]);
        CHECK(t.lbl_language && t.lbl_language[0]);
        CHECK(t.btn_play && t.btn_play[0]);
        CHECK(t.btn_reset && t.btn_reset[0]);
        CHECK(t.btn_save && t.btn_save[0]);
        CHECK(t.audio_no_active && t.audio_no_active[0]);
        CHECK(t.toast_saved && t.toast_saved[0]);
        CHECK(t.toast_height_reset && t.toast_height_reset[0]);
        for (int k = 0; k < 3; ++k) CHECK(t.win_mode_items[k] && t.win_mode_items[k][0]);
        for (int k = 0; k < 3; ++k) CHECK(t.res_scale_items[k] && t.res_scale_items[k][0]);
        for (int k = 0; k < 4; ++k) CHECK(t.aniso_items[k] && t.aniso_items[k][0]);
        for (int k = 0; k < 3; ++k) CHECK(t.post_items[k] && t.post_items[k][0]);
        for (int k = 0; k < 3; ++k) CHECK(t.present_items[k] && t.present_items[k][0]);
        for (int k = 0; k < 6; ++k) CHECK(t.fps_items[k] && t.fps_items[k][0]);
        for (int k = 0; k < 4; ++k) CHECK(t.controller_style_items[k] && t.controller_style_items[k][0]);
        for (int k = 0; k < 9; ++k) CHECK(t.kb_keys[k] && t.kb_keys[k][0] && t.kb_descs[k] && t.kb_descs[k][0]);
        const wchar_t* face = launcher_ui_font_face(lang);
        CHECK(face && face[0]);
    }
    CHECK(std::wstring(launcher_ui_font_face(GameLanguage::Ja)) == L"Yu Gothic UI");
    CHECK(std::wstring(launcher_ui_font_face(GameLanguage::Ko)) == L"Malgun Gothic");
    CHECK(std::wstring(launcher_ui_font_face(GameLanguage::ZhCn)) == L"Microsoft YaHei UI");
    CHECK(std::wstring(launcher_ui_font_face(GameLanguage::ZhTw)) == L"Microsoft JhengHei UI");
}

int main() {
    memory_and_hle_thunks();
    rom_paths_cannot_escape();
    standard_allocator_frees_and_coalesces();
    prefix_handlers_answer_unregistered_imports();
    nvn_procs_table();
    loads_main_elf_if_present();
    desktop_input_and_hid_npad();
    audio_memory_pool_and_account_async_event();
    audio_dsp_mixer_and_out_tests();
    host_settings_ini_and_audio_pref_tests();
    controller_style_and_bffnt_icon_remap_tests();
    game_language_and_launcher_i18n_tests();
    return test_result("runtime_test");
}

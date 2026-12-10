#include "gfx/nvn/nvn_shim.h"

#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "gfx/nvn/nvn_internal.h"
#include "gfx/vk/vk_context.h"

namespace armsvr {
namespace {

constexpr NvnProcInfo kProcs[] = {
#define NVN_PROC(name, cell) {#name, cell},
#include "gfx/nvn/generated/nvn_procs.inc"
#undef NVN_PROC
};

HleTable* g_table = nullptr;

const std::unordered_set<std::string>& known_names() {
    static const std::unordered_set<std::string> names = [] {
        std::unordered_set<std::string> s;
        for (const auto& p : kProcs) s.insert(p.name);
        return s;
    }();
    return names;
}

void return_proc(GuestContext& c, GuestMemory& m, GuestAddr name_ptr) {
    std::string name = m.read_cstr(name_ptr, 128);
    if (!known_names().count(name)) {
        log("nvn: game asked for unknown proc '%s'", name.c_str());
        c.x[0] = 0;
        return;
    }
    c.x[0] = g_table->resolve(name);
}

// void* nvnBootstrapLoader(const char* name)
void bootstrap_loader(GuestContext& c, GuestMemory& m) { return_proc(c, m, c.x[0]); }
// PFNNVNGENERICFUNCPTRPROC nvnDeviceGetProcAddress(const NVNdevice*, const char* name)
void device_get_proc_address(GuestContext& c, GuestMemory& m) { return_proc(c, m, c.x[1]); }

// Device builder: only the flags matter (debug layer levels); kept on the host, keyed by builder address.
std::unordered_map<GuestAddr, std::uint32_t> g_device_flags;
void device_builder_set_defaults(GuestContext& c, GuestMemory&) { g_device_flags[c.x[0]] = 0; }
void device_builder_set_flags(GuestContext& c, GuestMemory&) { g_device_flags[c.x[0]] = static_cast<std::uint32_t>(c.x[1]); }

// NVNboolean nvnDeviceInitialize(NVNdevice*, const NVNdeviceBuilder*): creates the process-wide Vulkan device.
void device_initialize(GuestContext& c, GuestMemory&) {
    std::string error;
    const bool ok = vk::context().create(error);
    if (!ok) log("nvnDeviceInitialize: %s", error.c_str());
    c.x[0] = ok;
}

// void nvnDeviceInstallDebugCallback(NVNdevice*, PFNNVNDEBUGCALLBACKPROC, void* user, NVNboolean enable): no NVN debug layer here.
void nop(GuestContext&, GuestMemory&) {}

// void nvnDeviceGetInteger(const NVNdevice*, NVNdeviceInfo, int* value)
// Gfx_init (Ghidra 00d6bbe0) requires API major == 0x35 and minor > 0x68.
void device_get_integer(GuestContext& c, GuestMemory& m) {
    const std::uint32_t info = static_cast<std::uint32_t>(c.x[1]);
    // 0xf/0x10: texture/sampler descriptor size, 0x11/0x12: reserved texture/sampler descriptors (the game
    // sizes its descriptor pool as size*count at 0x894334c). Values are the Maxwell ones; others report 0.
    std::int32_t value = 0;
    switch (info) {
        case 0x0: value = 0x35; break;
        case 0x1: value = 0x69; break;
        case 0x2: value = 14; break;
        case 0x3: value = 0x10000; break;
        case 0x4: value = 256; break;
        case 0xa: value = 16; break;
        case 0xd: value = 4; break;
        case 0xf: case 0x10: value = 32; break;
        case 0x11: case 0x12: value = 256; break;
        case 0x13: value = 4; break;
        case 0x14: value = 8; break;
        // shader scratch memory (sized at 0x8c6c290: scale factor, alignment, granularity); unused by Vulkan
        case 0x18: value = 256; break;
        case 0x19: value = 0x1000; break;
        case 0x1a: value = 0x20000; break;
        case 0x35: value = 4; break;
        case 0x36: value = 32; break;
        case 0x38: value = 32; break;
        case 0x39: value = 128; break;
        case 0x3a: value = 0x10000; break;
        case 0x3c: value = 4; break;
        default: break;
    }
    if (m.contains(c.x[2], 4)) m.write<std::int32_t>(c.x[2], value);
}

}  // namespace

namespace nvn {
std::mutex& nvn_mutex() {
    static std::mutex lock;  // host state shared by all guest threads
    return lock;
}
}  // namespace nvn

std::span<const NvnProcInfo> nvn_procs() { return kProcs; }

void register_nvn(HleTable& t) {
    t.serialize = &nvn::nvn_mutex();
    g_table = &t;
    t.add("nvnBootstrapLoader", bootstrap_loader);
    for (const auto& p : kProcs) t.resolve(p.name);  // stable thunk per proc, unimplemented by default
    t.add("nvnDeviceGetProcAddress", device_get_proc_address);
    t.add("nvnDeviceInitialize", device_initialize);
    {
        std::mutex* saved_ser = t.serialize;
        t.serialize = nullptr;
        t.add("nvnDeviceGetInteger", device_get_integer);
        t.add("nvnDeviceInstallDebugCallback", nop);
        t.serialize = saved_ser;
    }
    t.add("nvnDeviceBuilderSetDefaults", device_builder_set_defaults);
    t.add("nvnDeviceBuilderSetFlags", device_builder_set_flags);
    register_nv_vi(t);
    register_nvn_core(t);
    register_nvn_state(t);
    t.serialize = nullptr;
}

}  // namespace armsvr

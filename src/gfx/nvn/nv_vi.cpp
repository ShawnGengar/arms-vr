// nv:: (graphics driver set-up) and nn::vi (display, layer, native window, vsync event).
// The driver memory hooks are recorded but unused: the shim keeps its own state on the host.
// Display/layer/window are fake handles pointing at a committed guest page, so the game can pass them
// around (or even peek into them) safely.
#include "gfx/nvn/nvn_shim.h"
#include "runtime/nn_os_sync.h"

namespace armsvr {
namespace {

constexpr GuestAddr kViObjects = 0xC'4000'0000;  // display, layer, native window: one page each
constexpr GuestAddr kDisplay = kViObjects, kLayer = kViObjects + 0x1000, kNativeWindow = kViObjects + 0x2000;

struct DriverHooks { GuestAddr alloc = 0, free = 0, realloc = 0, user = 0; } g_hooks;

void nop(GuestContext&, GuestMemory&) {}
void ok(GuestContext& c, GuestMemory&) { c.x[0] = 0; }

// void SetGraphicsAllocator(void* (*alloc)(size_t, size_t, void*), void (*free)(void*, void*),
//                           void* (*realloc)(void*, size_t, void*), void* user)
void set_graphics_allocator(GuestContext& c, GuestMemory&) { g_hooks = {c.x[0], c.x[1], c.x[2], c.x[3]}; }

bool out_handle(GuestMemory& m, GuestAddr out, GuestAddr value) {
    if (!m.contains(out, 8)) return false;
    m.commit(kViObjects, 0x3000);
    m.write<std::uint64_t>(out, value);
    return true;
}
void open_default_display(GuestContext& c, GuestMemory& m) { c.x[0] = out_handle(m, c.x[0], kDisplay) ? 0 : 0x272; }
void create_layer(GuestContext& c, GuestMemory& m) { c.x[0] = out_handle(m, c.x[0], kLayer) ? 0 : 0x272; }
void get_native_window(GuestContext& c, GuestMemory& m) { c.x[0] = out_handle(m, c.x[0], kNativeWindow) ? 0 : 0x272; }
// Result GetDisplayVsyncEvent(SystemEventType* out, Display*): waits on it are paced at 60 Hz.
void get_display_vsync_event(GuestContext& c, GuestMemory&) {
    register_vsync_event(c.x[0]);
    c.x[0] = 0;
}

}  // namespace

void register_nv_vi(HleTable& t) {
    t.add("_ZN2nv20SetGraphicsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_", set_graphics_allocator);
    t.add("_ZN2nv28SetGraphicsDevtoolsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_", nop);
    t.add("_ZN2nv18InitializeGraphicsEPvm", nop);
    t.add("_ZN2nn2vi10InitializeEv", nop);
    t.add("_ZN2nn2vi18OpenDefaultDisplayEPPNS0_7DisplayE", open_default_display);
    t.add("_ZN2nn2vi11CreateLayerEPPNS0_5LayerEPNS0_7DisplayE", create_layer);
    t.add("_ZN2nn2vi19SetLayerScalingModeEPNS0_5LayerENS0_11ScalingModeE", ok);
    t.add("_ZN2nn2vi20GetDisplayVsyncEventEPNS_2os15SystemEventTypeEPNS0_7DisplayE", get_display_vsync_event);
    t.add("_ZN2nn2vi15GetNativeWindowEPPvPNS0_5LayerE", get_native_window);
}

}  // namespace armsvr

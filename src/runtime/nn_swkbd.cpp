// nn::swkbd: only the buffer-size queries the game uses to pre-allocate memory. The on-screen keyboard is never opened
// on PC (names come from the host later), so any plausible page-aligned size works.
#include "runtime/hle.h"

namespace armsvr {
namespace {

void size_64k(GuestContext& c, GuestMemory&) { c.x[0] = 0x10000; }

}  // namespace

void register_nn_swkbd(HleTable& t) {
    t.add("_ZN2nn5swkbd25GetRequiredWorkBufferSizeEb", size_64k);
    t.add("_ZN2nn5swkbd27GetRequiredStringBufferSizeEv", size_64k);
    t.add("_ZN2nn5swkbd34GetRequiredTextCheckWorkBufferSizeEv", size_64k);
}

}  // namespace armsvr

#pragma once
// Interface between the static recompiler output and the runtime.
#include <span>

#include "core/guest.h"

namespace armsvr {

// Every recompiled guest function, HLE service and VR hook has this signature:
// arguments and results travel in GuestContext registers (AAPCS64), memory through GuestMemory.
using GuestFn = void (*)(GuestContext&, GuestMemory&);

struct RecompEntry {
    GuestAddr addr;  // guest entry address (load base already applied by the recompiler)
    GuestFn fn;
};

// Sorted by addr. Implemented by recomp/generated/*.cpp, written by the recompiler.
std::span<const RecompEntry> recompiled_functions();

}  // namespace armsvr

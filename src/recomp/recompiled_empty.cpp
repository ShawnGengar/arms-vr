// Used only when src/recomp/generated/ is empty (the recompiler has not run yet).
#include "recomp/recompiled.h"

namespace armsvr {

std::span<const RecompEntry> recompiled_functions() { return {}; }

}  // namespace armsvr

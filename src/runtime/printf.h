#pragma once
#include <string>

#include "core/guest.h"

namespace armsvr {

// Formats the guest printf-style string at `fmt_addr`; the variadic arguments start after `fixed_int_args`
// integer arguments already used by the callee (x0..). Stops the guest on a bad pointer or unsupported conversion.
std::string guest_printf(GuestContext& c, GuestMemory& m, GuestAddr fmt_addr, int fixed_int_args);

}  // namespace armsvr

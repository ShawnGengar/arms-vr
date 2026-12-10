#pragma once
// Fixed guest addresses outside the main image (all inside the GuestMemory reserve; see core/guest.h).
#include "core/guest.h"

namespace armsvr {

inline constexpr GuestAddr kGuestTls = 0xC'0000'0000;         // main thread TLS block (TPIDRRO_EL0)
inline constexpr GuestAddr kGuestMainThread = 0xC'3000'0000;  // main thread's nn::os::ThreadType object (0x1000 bytes)
inline constexpr GuestAddr kGuestStackTop = 0xD'0000'0000;
inline constexpr GuestAddr kGuestStackSize = 8 << 20;
inline constexpr GuestAddr kGuestHidVtables = 0xC'4001'0000;  // fake vtable page for nn::hid::Vibration* SDK classes
inline constexpr GuestAddr kGuestThreadTls = 0xC'5000'0000;  // TLS block of created thread #id at + id * 0x1000
inline constexpr std::uint64_t kGuestMaxThreads = 0x1000;

}  // namespace armsvr

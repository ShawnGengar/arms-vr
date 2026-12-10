#include "core/guest.h"

#include <cstdlib>
#include <windows.h>

namespace armsvr {

GuestMemory::GuestMemory() {
    base_ = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, kSize, MEM_RESERVE, PAGE_NOACCESS));
    if (!base_) {
        log("cannot reserve %llu bytes of address space for the guest", static_cast<unsigned long long>(kSize));
        std::abort();
    }
}

GuestMemory::~GuestMemory() { VirtualFree(base_, 0, MEM_RELEASE); }

bool GuestMemory::is_readable(GuestAddr a, std::uint64_t n) const {
    if (n == 0) return contains(a, 0);
    if (!contains(a, n)) return false;
    constexpr DWORD kReadableMask = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ |
                                    PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    std::uint64_t cur = a;
    const std::uint64_t end = a + n;
    while (cur < end) {
        MEMORY_BASIC_INFORMATION mbi{};
        const std::uint8_t* ptr = base_ + cur;
        if (VirtualQuery(ptr, &mbi, sizeof mbi) == 0) return false;
        if (mbi.State != MEM_COMMIT) return false;
        if ((mbi.Protect & PAGE_GUARD) != 0 || (mbi.Protect & kReadableMask) == 0) return false;
        const auto region_start = reinterpret_cast<std::uintptr_t>(mbi.BaseAddress);
        const auto region_end = region_start + mbi.RegionSize;
        const auto cur_ptr = reinterpret_cast<std::uintptr_t>(ptr);
        if (cur_ptr < region_start || region_end <= cur_ptr) return false;
        const std::uint64_t avail = static_cast<std::uint64_t>(region_end - cur_ptr);
        if (avail >= end - cur) return true;
        cur += avail;
    }
    return true;
}

bool GuestMemory::commit(GuestAddr a, std::uint64_t n) {
    if (n == 0) return true;
    if (!contains(a, n)) return false;
    return VirtualAlloc(base_ + a, n, MEM_COMMIT, PAGE_READWRITE) != nullptr;
}

std::string GuestMemory::read_cstr(GuestAddr a, std::size_t max_len) const {
    std::string s;
    for (std::size_t i = 0; i < max_len && contains(a + i, 1); ++i) {
        char c = static_cast<char>(*host(a + i));
        if (c == '\0') break;
        s.push_back(c);
    }
    return s;
}

}  // namespace armsvr

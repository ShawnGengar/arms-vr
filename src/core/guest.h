#pragma once
// Guest (AArch64) state shared by recompiled code, HLE services and hooks.
#include <array>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace armsvr {

using GuestAddr = std::uint64_t;

struct alignas(16) V128 {
    std::uint64_t lo = 0, hi = 0;
};

// AArch64 user-mode registers. One per guest thread; recompiled functions take it by reference.
struct GuestContext {
    std::array<std::uint64_t, 31> x{};  // X0..X30 (X29 = FP, X30 = LR)
    std::uint64_t sp = 0;
    std::uint64_t pc = 0;  // only meaningful at dispatch boundaries
    std::uint32_t nzcv = 0;
    std::uint32_t fpcr = 0, fpsr = 0;
    std::array<V128, 32> v{};  // V0..V31 (S/D/Q views)
    std::uint64_t tpidr_el0 = 0, tpidrro_el0 = 0;
    GuestAddr exclusive_addr = ~GuestAddr{0};  // LDXR/STXR monitor
    std::uint64_t exclusive_value = 0;

    float s(int i) const { float f; std::memcpy(&f, &v[i].lo, sizeof f); return f; }
    void set_s(int i, float f) { v[i] = {}; std::memcpy(&v[i].lo, &f, sizeof f); }
};

// Flat guest address space: host pointer = base + guest address.
// Reserved once (no physical memory used), committed on demand.
class GuestMemory {
public:
    static constexpr std::uint64_t kSize = 64ull << 30;  // 64 GiB: image, heap, stacks, scratch

    GuestMemory();
    ~GuestMemory();
    GuestMemory(const GuestMemory&) = delete;
    GuestMemory& operator=(const GuestMemory&) = delete;

    bool contains(GuestAddr a, std::uint64_t n) const { return a <= kSize && n <= kSize - a; }
    bool is_readable(GuestAddr a, std::uint64_t n) const;  // true if entire [a, a+n) is committed and readable
    bool commit(GuestAddr a, std::uint64_t n);  // read/write; false if out of range or OS failure

    std::uint8_t* host(GuestAddr a) const { return base_ + a; }  // hot path: no bounds check
    template <class T> T read(GuestAddr a) const { T v; std::memcpy(&v, host(a), sizeof v); return v; }
    template <class T> void write(GuestAddr a, const T& v) { std::memcpy(host(a), &v, sizeof v); }
    std::string read_cstr(GuestAddr a, std::size_t max_len = 4096) const;  // bounded, for HLE arguments

private:
    std::uint8_t* base_ = nullptr;
};

// Thrown to stop guest execution cleanly (missing HLE, unsupported instruction, unknown call target).
struct GuestStop {
    std::string reason;
    GuestAddr pc = 0;
};

#if defined(__clang__) || defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
inline void log(const char* fmt, ...) {
    char buf[1024];  // one stdio call per line: lines from different guest threads do not interleave
    std::va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "[arms-vr] %s\n", buf);
}

}  // namespace armsvr

#pragma once
// Runtime support used by recompiled code (src/recomp/generated/*.cpp, written by src/tools/recomp).
// Inline helpers implement AArch64 semantics; the out-of-line functions live in runtime/rt.cpp.
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

#include "recomp/recompiled.h"

namespace armsvr::rt {

// ---- control flow (runtime/rt.cpp) -----------------------------------------------------------
void call(GuestContext& c, GuestMemory& m, GuestAddr target);  // BLR/BR/BL to non-recompiled targets
[[noreturn]] void unimplemented_insn(GuestContext& c, GuestAddr pc, std::uint32_t opcode);
[[noreturn]] void svc(GuestContext& c, GuestAddr pc, std::uint32_t imm);
[[noreturn]] void brk(GuestContext& c, GuestAddr pc, std::uint32_t imm);
[[noreturn]] void fell_off(GuestContext& c, GuestAddr end);  // execution ran past the end of a function
std::uint64_t sysreg_read(GuestContext& c, GuestAddr pc, std::uint32_t enc);  // enc = op0:op1:CRn:CRm:op2
void sysreg_write(GuestContext& c, GuestAddr pc, std::uint32_t enc, std::uint64_t v);

// ---- flags (NZCV in bits 31..28, the PSTATE layout MRS NZCV returns) -------------------------
inline bool cond(std::uint32_t f, unsigned cc) {
    const bool n = f >> 31 & 1, z = f >> 30 & 1, c = f >> 29 & 1, v = f >> 28 & 1;
    bool r;
    switch (cc >> 1) {
        case 0: r = z; break;
        case 1: r = c; break;
        case 2: r = n; break;
        case 3: r = v; break;
        case 4: r = c && !z; break;
        case 5: r = n == v; break;
        case 6: r = n == v && !z; break;
        default: r = true; break;
    }
    return (cc & 1) && cc != 15 ? !r : r;
}

// AddWithCarry(x, y, carry_in): subtraction passes ~y and carry 1.
template <class T> inline T adds(T x, T y, unsigned carry, std::uint32_t& nzcv) {
    using S = std::make_signed_t<T>;
    constexpr int bits = sizeof(T) * 8;
    const T r = static_cast<T>(x + y + carry);
    bool c;
    if constexpr (bits == 64)
        c = ((static_cast<unsigned __int128>(x) + y + carry) >> 64) != 0;
    else
        c = ((static_cast<std::uint64_t>(x) + y + carry) >> 32) != 0;
    const bool v = static_cast<S>((x ^ r) & (y ^ r)) < 0;
    nzcv = (static_cast<std::uint32_t>(static_cast<S>(r) < 0) << 31) | (static_cast<std::uint32_t>(r == 0) << 30) |
           (static_cast<std::uint32_t>(c) << 29) | (static_cast<std::uint32_t>(v) << 28);
    return r;
}

template <class T> inline std::uint32_t nz(T r) {  // logical ops: C = V = 0
    return (static_cast<std::uint32_t>(static_cast<std::make_signed_t<T>>(r) < 0) << 31) |
           (static_cast<std::uint32_t>(r == 0) << 30);
}

inline unsigned carry(std::uint32_t nzcv) { return nzcv >> 29 & 1; }

// ---- integer helpers -------------------------------------------------------------------------
template <class T> inline T ror(T v, unsigned s) { return std::rotr(v, static_cast<int>(s)); }
template <class T> inline T asr(T v, unsigned s) { return static_cast<T>(static_cast<std::make_signed_t<T>>(v) >> s); }

inline std::uint64_t extend(std::uint64_t v, unsigned option, unsigned shift) {
    std::uint64_t r;
    switch (option) {
        case 0: r = static_cast<std::uint8_t>(v); break;
        case 1: r = static_cast<std::uint16_t>(v); break;
        case 2: r = static_cast<std::uint32_t>(v); break;
        case 3: r = v; break;
        case 4: r = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int8_t>(v))); break;
        case 5: r = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int16_t>(v))); break;
        case 6: r = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(v))); break;
        default: r = v; break;
    }
    return r << shift;
}

template <class T> inline T udiv(T a, T b) { return b ? static_cast<T>(a / b) : T{0}; }
template <class T> inline T sdiv(T a, T b) {
    using S = std::make_signed_t<T>;
    const S x = static_cast<S>(a), y = static_cast<S>(b);
    if (y == 0) return 0;
    if (x == std::numeric_limits<S>::min() && y == -1) return a;
    return static_cast<T>(x / y);
}
inline std::uint64_t umulh(std::uint64_t a, std::uint64_t b) {
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
}
inline std::uint64_t smulh(std::uint64_t a, std::uint64_t b) {
    return static_cast<std::uint64_t>((static_cast<__int128>(static_cast<std::int64_t>(a)) * static_cast<std::int64_t>(b)) >> 64);
}

template <class T> inline T rbit(T v) {
    T r = 0;
    for (unsigned i = 0; i < sizeof(T) * 8; ++i) r = static_cast<T>((r << 1) | ((v >> i) & 1));
    return r;
}
template <class T> inline T bswap(T v) {
    T r = 0;
    for (unsigned i = 0; i < sizeof(T); ++i) r = static_cast<T>((r << 8) | ((v >> (8 * i)) & 0xFF));
    return r;
}
template <class T> inline T rev16(T v) {  // swap bytes inside every halfword
    constexpr T m = static_cast<T>(0x00FF00FF00FF00FFull);
    return static_cast<T>(((v >> 8) & m) | ((v & m) << 8));
}
inline std::uint64_t rev32(std::uint64_t v) {  // byte-reverse each 32-bit word of a 64-bit value
    return (static_cast<std::uint64_t>(bswap(static_cast<std::uint32_t>(v >> 32))) << 32) | bswap(static_cast<std::uint32_t>(v));
}
template <class T> inline T clz(T v) { return static_cast<T>(std::countl_zero(v)); }
template <class T> inline T cls(T v) {
    const T x = static_cast<T>(v ^ static_cast<T>(asr<T>(v, 1)));  // bit i set where bits i and i+1 differ
    return static_cast<T>(std::countl_zero(x) - 1);
}

// ---- memory ----------------------------------------------------------------------------------
template <class T> inline T ld(GuestMemory& m, GuestAddr a) { return m.read<T>(a); }
template <class T> inline void st(GuestMemory& m, GuestAddr a, T v) { m.write<T>(a, v); }

// LDXR/STXR: the monitor remembers address and value; STXR succeeds if memory still holds that value.
template <class T> inline T ldx(GuestContext& c, GuestMemory& m, GuestAddr a) {
    const T v = std::atomic_ref<T>(*reinterpret_cast<T*>(m.host(a))).load(std::memory_order_seq_cst);
    c.exclusive_addr = a;
    c.exclusive_value = v;
    return v;
}
template <class T> inline std::uint32_t stx(GuestContext& c, GuestMemory& m, GuestAddr a, T v) {
    if (c.exclusive_addr != a) return 1;
    c.exclusive_addr = ~GuestAddr{0};
    T expected = static_cast<T>(c.exclusive_value);
    return std::atomic_ref<T>(*reinterpret_cast<T*>(m.host(a))).compare_exchange_strong(expected, v) ? 0u : 1u;
}
template <class T> inline T lda(GuestMemory& m, GuestAddr a) {
    return std::atomic_ref<T>(*reinterpret_cast<T*>(m.host(a))).load(std::memory_order_seq_cst);
}
template <class T> inline void stl(GuestMemory& m, GuestAddr a, T v) {
    std::atomic_ref<T>(*reinterpret_cast<T*>(m.host(a))).store(v, std::memory_order_seq_cst);
}

// SIMD&FP register loads/stores of 1..16 bytes (loads zero the rest of the register).
inline void vld(GuestContext& c, GuestMemory& m, int t, GuestAddr a, unsigned n) {
    c.v[t] = {};
    std::memcpy(&c.v[t], m.host(a), n);
}
inline void vst(const GuestContext& c, GuestMemory& m, int t, GuestAddr a, unsigned n) { std::memcpy(m.host(a), &c.v[t], n); }

// ---- floating point (scalar) -----------------------------------------------------------------
// shortcut: FPCR is ignored (round-to-nearest, no flush-to-zero, no default-NaN); honour it if a title needs it.
inline float gs(const GuestContext& c, int n) { float f; std::memcpy(&f, &c.v[n].lo, 4); return f; }
inline double gd(const GuestContext& c, int n) { double f; std::memcpy(&f, &c.v[n].lo, 8); return f; }
inline void ss(GuestContext& c, int n, float f) { c.v[n] = {}; std::memcpy(&c.v[n].lo, &f, 4); }
inline void sd(GuestContext& c, int n, double f) { c.v[n] = {}; std::memcpy(&c.v[n].lo, &f, 8); }

template <class F> inline std::uint32_t fcmp(F a, F b) {
    if (std::isnan(a) || std::isnan(b)) return 0x3u << 28;
    if (a == b) return 0x6u << 28;
    return a < b ? 0x8u << 28 : 0x2u << 28;
}
template <class F> inline F fmax_arm(F a, F b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<F>::quiet_NaN();
    if (a == 0 && b == 0) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
template <class F> inline F fmin_arm(F a, F b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<F>::quiet_NaN();
    if (a == 0 && b == 0) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
template <class F> inline F fmaxnm(F a, F b) { return std::isnan(a) ? b : std::isnan(b) ? a : fmax_arm(a, b); }
template <class F> inline F fminnm(F a, F b) { return std::isnan(a) ? b : std::isnan(b) ? a : fmin_arm(a, b); }

// Rounding: 0 = nearest-even, 1 = +inf, 2 = -inf, 3 = zero, 4 = nearest-away.
template <class F> inline F fround(F v, int mode) {
    switch (mode) {
        case 1: return std::ceil(v);
        case 2: return std::floor(v);
        case 3: return std::trunc(v);
        case 4: return std::round(v);
        default: return std::nearbyint(v);
    }
}
// FCVT*S/U: round, saturate, NaN -> 0.
template <class I, class F> inline I fcvt_int(F v, int mode) {
    if (std::isnan(v)) return 0;
    const F r = fround(v, mode);
    if (r >= static_cast<F>(std::numeric_limits<I>::max())) return std::numeric_limits<I>::max();
    if (r <= static_cast<F>(std::numeric_limits<I>::min())) return std::numeric_limits<I>::min();
    return static_cast<I>(r);
}

}  // namespace armsvr::rt

#include "recomp/rt_simd.h"

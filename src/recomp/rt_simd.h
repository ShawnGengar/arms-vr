#pragma once
// Advanced SIMD (NEON) support for recompiled code. Included from recomp/rt.h.
// A vector register is a V128 (16 bytes, little-endian lanes). Scalar SIMD&FP operations use the
// same helpers with N = 1; every write zeroes the bits above the result, like AArch64 does.
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "core/guest.h"

namespace armsvr::rt {

// ---- lane access -----------------------------------------------------------------------------
template <class T> inline T vget(const V128& v, int i) {
    T x;
    std::memcpy(&x, reinterpret_cast<const std::uint8_t*>(&v) + i * sizeof(T), sizeof x);
    return x;
}
template <class T> inline void vput(V128& v, int i, T x) {
    std::memcpy(reinterpret_cast<std::uint8_t*>(&v) + i * sizeof(T), &x, sizeof x);
}

template <class T> using UI = std::make_unsigned_t<T>;
template <class T> using SI = std::make_signed_t<T>;
template <class T> using Wide = std::conditional_t<(sizeof(T) < 4), std::uint32_t, UI<T>>;  // no signed-overflow UB

// ---- floating point lane types: uint32_t = float, uint64_t = double ---------------------------
template <class T> using FpOf = std::conditional_t<sizeof(T) == 4, float, double>;
template <class F> using BitsOf = std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
template <class F> inline F to_fp(BitsOf<F> b) { return std::bit_cast<F>(b); }
template <class F> inline BitsOf<F> from_fp(F f) { return std::bit_cast<BitsOf<F>>(f); }
template <class F> constexpr BitsOf<F> quiet_bit() { return BitsOf<F>(1) << (sizeof(F) == 4 ? 22 : 51); }

template <class F> inline bool is_snan(F x) { return std::isnan(x) && !(from_fp(x) & quiet_bit<F>()); }
template <class F> inline F quieted(F x) { return to_fp<F>(from_fp(x) | quiet_bit<F>()); }
template <class F> inline F default_nan() {
    return to_fp<F>((sizeof(F) == 4 ? BitsOf<F>(0x7F800000) : BitsOf<F>(0x7FF0000000000000ull)) | quiet_bit<F>());
}
// ARM NaN rules (FPCR.DN = 0): a signalling NaN wins (first operand first), then a quiet NaN; the result is quieted.
template <class F> inline bool nan_prop(F a, F b, F& out) {
    if (is_snan(a)) return out = quieted(a), true;
    if (is_snan(b)) return out = quieted(b), true;
    if (std::isnan(a)) return out = a, true;
    if (std::isnan(b)) return out = b, true;
    return false;
}
template <class F> inline F fix_nan(F r, bool inputs_nan) { return std::isnan(r) && !inputs_nan ? default_nan<F>() : r; }

namespace fp {
template <class F> inline F add(F a, F b) { F o; return nan_prop(a, b, o) ? o : fix_nan(a + b, false); }
template <class F> inline F sub(F a, F b) { F o; return nan_prop(a, b, o) ? o : fix_nan(a - b, false); }
template <class F> inline F mul(F a, F b) { F o; return nan_prop(a, b, o) ? o : fix_nan(a * b, false); }
template <class F> inline F div(F a, F b) { F o; return nan_prop(a, b, o) ? o : fix_nan(a / b, false); }
template <class F> inline F mulx(F a, F b) {
    F o;
    if (nan_prop(a, b, o)) return o;
    if ((std::isinf(a) && b == 0) || (a == 0 && std::isinf(b))) return std::signbit(a) != std::signbit(b) ? F(-2) : F(2);
    return a * b;
}
template <class F> inline F max(F a, F b) {
    F o;
    if (nan_prop(a, b, o)) return o;
    if (a == 0 && b == 0) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
template <class F> inline F min(F a, F b) {
    F o;
    if (nan_prop(a, b, o)) return o;
    if (a == 0 && b == 0) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
template <class F> inline F maxnm(F a, F b) {
    if (std::isnan(a) && !is_snan(a) && !std::isnan(b)) return b;
    if (std::isnan(b) && !is_snan(b) && !std::isnan(a)) return a;
    return max(a, b);
}
template <class F> inline F minnm(F a, F b) {
    if (std::isnan(a) && !is_snan(a) && !std::isnan(b)) return b;
    if (std::isnan(b) && !is_snan(b) && !std::isnan(a)) return a;
    return min(a, b);
}
// acc + n*m with a single rounding (FMLA/FMLS pass a negated n for FMLS).
template <class F> inline F muladd(F acc, F n, F m) {
    const bool any_nan = std::isnan(acc) || std::isnan(n) || std::isnan(m);
    if (is_snan(acc)) return quieted(acc);
    if (is_snan(n)) return quieted(n);
    if (is_snan(m)) return quieted(m);
    if (any_nan) {
        const bool invalid_mul = (std::isinf(n) && m == 0) || (n == 0 && std::isinf(m));
        if (std::isnan(acc) && invalid_mul) return default_nan<F>();
        return std::isnan(acc) ? acc : std::isnan(n) ? n : m;
    }
    return fix_nan(std::fma(n, m, acc), false);
}
// FRECPS/FRSQRTS: the Arm pseudocode negates the first operand before NaN processing, and the step
// functions are fused (the halving of FRSQRTS happens inside the fused operation, so it cannot overflow).
template <class F> inline F recps(F a, F b) {  // 2 - a*b
    a = -a;
    F o;
    if (nan_prop(a, b, o)) return o;
    if ((std::isinf(a) && b == 0) || (a == 0 && std::isinf(b))) return F(2);
    return fix_nan(std::fma(a, b, F(2)), false);
}
template <class F> inline F rsqrts(F a, F b) {  // (3 - a*b) / 2
    a = -a;
    F o;
    if (nan_prop(a, b, o)) return o;
    if ((std::isinf(a) && b == 0) || (a == 0 && std::isinf(b))) return F(1.5);
    return fix_nan(std::fma(a * F(0.5), b, F(1.5)), false);
}
template <class F> inline F sqrt_(F a) {
    if (std::isnan(a)) return is_snan(a) ? quieted(a) : a;
    if (a < 0) return default_nan<F>();
    return std::sqrt(a);
}

// FRECPE / FRSQRTE: the 9-bit lookup-free estimates from the Arm ARM pseudocode.
inline std::uint32_t recip_estimate(std::uint32_t a) {  // 256 <= a < 512 -> 256..511
    a = a * 2 + 1;
    const std::uint32_t b = (1u << 19) / a;
    return (b + 1) / 2;
}
inline std::uint32_t rsqrt_estimate(std::uint32_t a) {  // 128 <= a < 512 -> 256..511
    if (a < 256) a = a * 2 + 1;
    else a = ((a >> 1) << 1), a = (a + 1) * 2;
    std::uint64_t b = 512;
    while (static_cast<std::uint64_t>(a) * (b + 1) * (b + 1) < (1ull << 28)) ++b;
    return static_cast<std::uint32_t>((b + 1) / 2);
}
template <class F> inline F recpe(F x) {
    constexpr int fb = sizeof(F) == 4 ? 23 : 52, eb = sizeof(F) == 4 ? 8 : 11;
    using B = BitsOf<F>;
    if (std::isnan(x)) return is_snan(x) ? quieted(x) : x;
    const bool sign = std::signbit(x);
    if (std::isinf(x)) return sign ? F(-0.0) : F(0.0);
    if (x == 0) return sign ? -std::numeric_limits<F>::infinity() : std::numeric_limits<F>::infinity();
    const B bits = from_fp(x);
    B frac = bits & ((B(1) << fb) - 1);
    int exp = static_cast<int>((bits >> fb) & ((1 << eb) - 1));
    if (std::fabs(x) < std::ldexp(F(1), sizeof(F) == 4 ? -128 : -1024))
        return sign ? -std::numeric_limits<F>::infinity() : std::numeric_limits<F>::infinity();
    if (exp == 0) {
        if (!((frac >> (fb - 1)) & 1)) exp = -1, frac = (frac << 2) & ((B(1) << fb) - 1);
        else frac = (frac << 1) & ((B(1) << fb) - 1);
    }
    const std::uint32_t scaled = (1u << 8) | static_cast<std::uint32_t>((frac >> (fb - 8)) & 0xFF);
    const int bias2 = sizeof(F) == 4 ? 253 : 2045;
    int result_exp = bias2 - exp;
    const std::uint32_t est = recip_estimate(scaled);
    B rf = static_cast<B>(est & 0xFF) << (fb - 8);
    if (result_exp == 0) rf = (B(1) << (fb - 1)) | (rf >> 1);
    else if (result_exp == -1) rf = (B(1) << (fb - 2)) | (rf >> 2), result_exp = 0;
    return to_fp<F>((B(sign) << (fb + eb)) | (B(result_exp) << fb) | rf);
}
template <class F> inline F rsqrte(F x) {
    constexpr int fb = sizeof(F) == 4 ? 23 : 52, eb = sizeof(F) == 4 ? 8 : 11;
    using B = BitsOf<F>;
    if (std::isnan(x)) return is_snan(x) ? quieted(x) : x;
    if (x == 0) return std::signbit(x) ? -std::numeric_limits<F>::infinity() : std::numeric_limits<F>::infinity();
    if (std::signbit(x)) return default_nan<F>();
    if (std::isinf(x)) return F(0);
    const B bits = from_fp(x);
    B frac = bits & ((B(1) << fb) - 1);
    int exp = static_cast<int>((bits >> fb) & ((1 << eb) - 1));
    if (exp == 0) {
        while (!((frac >> (fb - 1)) & 1)) --exp, frac = (frac << 1) & ((B(1) << fb) - 1);
        frac = (frac << 1) & ((B(1) << fb) - 1);
    }
    std::uint32_t scaled;
    if (!(exp & 1)) scaled = (1u << 8) | static_cast<std::uint32_t>((frac >> (fb - 8)) & 0xFF);
    else scaled = (1u << 7) | static_cast<std::uint32_t>((frac >> (fb - 7)) & 0x7F);
    const int base = sizeof(F) == 4 ? 380 : 3068;
    const int result_exp = (base - exp) / 2;
    const std::uint32_t est = rsqrt_estimate(scaled);
    return to_fp<F>((B(result_exp) << fb) | (static_cast<B>(est & 0xFF) << (fb - 8)));
}
}  // namespace fp

// ---- integer lane operations (T chooses signedness: signed T for S*, unsigned T for U*) -----------
namespace op {
#define ARMSVR_BIN(NAME, EXPR) struct NAME { template <class T> T operator()(T a, T b) const { return EXPR; } };
ARMSVR_BIN(Add, T(Wide<T>(a) + Wide<T>(b)))
ARMSVR_BIN(Sub, T(Wide<T>(a) - Wide<T>(b)))
ARMSVR_BIN(Mul, T(Wide<T>(a) * Wide<T>(b)))
ARMSVR_BIN(And, T(a & b))
ARMSVR_BIN(Orr, T(a | b))
ARMSVR_BIN(Eor, T(a ^ b))
ARMSVR_BIN(Bic, T(a & ~b))
ARMSVR_BIN(Orn, T(a | ~b))
ARMSVR_BIN(Max, a > b ? a : b)
ARMSVR_BIN(Min, a < b ? a : b)
ARMSVR_BIN(Abd, T(a > b ? Wide<T>(static_cast<__int128>(a) - b) : Wide<T>(static_cast<__int128>(b) - a)))
ARMSVR_BIN(Hadd, T((static_cast<__int128>(a) + b) >> 1))
ARMSVR_BIN(Rhadd, T((static_cast<__int128>(a) + b + 1) >> 1))
ARMSVR_BIN(Hsub, T((static_cast<__int128>(a) - b) >> 1))
ARMSVR_BIN(Cgt, a > b ? T(~UI<T>(0)) : T(0))
ARMSVR_BIN(Cge, a >= b ? T(~UI<T>(0)) : T(0))
ARMSVR_BIN(Ceq, a == b ? T(~UI<T>(0)) : T(0))
ARMSVR_BIN(Ctst, (a & b) != 0 ? T(~UI<T>(0)) : T(0))
#undef ARMSVR_BIN

template <class T> inline T saturate(__int128 v) {
    constexpr __int128 lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
    return static_cast<T>(v < lo ? lo : v > hi ? hi : v);
}
struct Qadd { template <class T> T operator()(T a, T b) const { return saturate<T>(static_cast<__int128>(a) + b); } };
struct Qsub { template <class T> T operator()(T a, T b) const { return saturate<T>(static_cast<__int128>(a) - b); } };

// SSHL/USHL: shift by the signed low byte of b (negative = right shift).
struct Shl {
    template <class T> T operator()(T a, T b) const {
        constexpr int bits = sizeof(T) * 8;
        const int s = static_cast<std::int8_t>(static_cast<std::uint8_t>(b));
        if (s >= 0) return s >= bits ? T(0) : T(UI<T>(a) << s);
        if (-s >= bits) return std::is_signed_v<T> && a < 0 ? T(-1) : T(0);
        return T(a >> -s);
    }
};
struct Rshl {  // SRSHL/URSHL
    template <class T> T operator()(T a, T b) const {
        constexpr int bits = sizeof(T) * 8;
        const int s = static_cast<std::int8_t>(static_cast<std::uint8_t>(b));
        if (s >= 0) return s >= bits ? T(0) : T(UI<T>(a) << s);
        if (-s > bits) return T(0);
        return T((static_cast<__int128>(a) + (static_cast<__int128>(1) << (-s - 1))) >> -s);
    }
};
// SQDMULH / SQRDMULH (T signed, 16 or 32 bit).
template <bool Round> struct Qdmulh {
    template <class T> T operator()(T a, T b) const {
        __int128 p = static_cast<__int128>(a) * b * 2;
        if (Round) p += static_cast<__int128>(1) << (sizeof(T) * 8 - 1);
        return saturate<T>(p >> (sizeof(T) * 8));
    }
};
// FP three-same: lanes are uint32_t (float) or uint64_t (double).
#define ARMSVR_FBIN(NAME, EXPR) struct NAME { template <class T> T operator()(T x, T y) const { using F = FpOf<T>; F a = to_fp<F>(x), b = to_fp<F>(y); return from_fp<F>(EXPR); } };
ARMSVR_FBIN(FAdd, fp::add(a, b))
ARMSVR_FBIN(FSub, fp::sub(a, b))
ARMSVR_FBIN(FMul, fp::mul(a, b))
ARMSVR_FBIN(FDiv, fp::div(a, b))
ARMSVR_FBIN(FMulx, fp::mulx(a, b))
ARMSVR_FBIN(FMax, fp::max(a, b))
ARMSVR_FBIN(FMin, fp::min(a, b))
ARMSVR_FBIN(FMaxnm, fp::maxnm(a, b))
ARMSVR_FBIN(FMinnm, fp::minnm(a, b))
ARMSVR_FBIN(FAbd, [&] { F o; if (nan_prop(a, b, o)) return o; return std::fabs(fp::sub(a, b)); }())
ARMSVR_FBIN(FRecps, fp::recps(a, b))
ARMSVR_FBIN(FRsqrts, fp::rsqrts(a, b))
#undef ARMSVR_FBIN
#define ARMSVR_FCMP(NAME, EXPR) struct NAME { template <class T> T operator()(T x, T y) const { using F = FpOf<T>; F a = to_fp<F>(x), b = to_fp<F>(y); return (EXPR) ? T(~T(0)) : T(0); } };
ARMSVR_FCMP(FCeq, a == b)
ARMSVR_FCMP(FCge, a >= b)
ARMSVR_FCMP(FCgt, a > b)
ARMSVR_FCMP(FCle, a <= b)
ARMSVR_FCMP(FClt, a < b)
ARMSVR_FCMP(FAcge, std::fabs(a) >= std::fabs(b))
ARMSVR_FCMP(FAcgt, std::fabs(a) > std::fabs(b))
#undef ARMSVR_FCMP
}  // namespace op

// ---- lane-wise drivers -------------------------------------------------------------------------
template <class T, int N, class F> inline void vmap3(GuestContext& c, int d, int n, int m, F f) {
    V128 out{};
    for (int i = 0; i < N; ++i) vput<T>(out, i, f(vget<T>(c.v[n], i), vget<T>(c.v[m], i)));
    c.v[d] = out;
}
// Same, with an accumulator (MLA/MLS/SABA/FMLA...): f(acc, a, b).
template <class T, int N, class F> inline void vmap3acc(GuestContext& c, int d, int n, int m, F f) {
    V128 out{};
    for (int i = 0; i < N; ++i) vput<T>(out, i, f(vget<T>(c.v[d], i), vget<T>(c.v[n], i), vget<T>(c.v[m], i)));
    c.v[d] = out;
}
template <class T, int N, class F> inline void vmap2(GuestContext& c, int d, int n, F f) {
    V128 out{};
    for (int i = 0; i < N; ++i) vput<T>(out, i, f(vget<T>(c.v[n], i)));
    c.v[d] = out;
}
// By element: f(a, e) with e = lane `idx` of Vm, broadcast.
template <class T, int N, class F> inline void vmap_elem(GuestContext& c, int d, int n, int m, int idx, F f) {
    V128 out{};
    const T e = vget<T>(c.v[m], idx);
    for (int i = 0; i < N; ++i) vput<T>(out, i, f(vget<T>(c.v[n], i), e));
    c.v[d] = out;
}
template <class T, int N, class F> inline void vmap_elem_acc(GuestContext& c, int d, int n, int m, int idx, F f) {
    V128 out{};
    const T e = vget<T>(c.v[m], idx);
    for (int i = 0; i < N; ++i) vput<T>(out, i, f(vget<T>(c.v[d], i), vget<T>(c.v[n], i), e));
    c.v[d] = out;
}
// Pairwise: lower half from Vn pairs, upper half from Vm pairs.
template <class T, int N, class F> inline void vpair(GuestContext& c, int d, int n, int m, F f) {
    V128 out{};
    for (int i = 0; i < N / 2; ++i) {
        vput<T>(out, i, f(vget<T>(c.v[n], 2 * i), vget<T>(c.v[n], 2 * i + 1)));
        vput<T>(out, N / 2 + i, f(vget<T>(c.v[m], 2 * i), vget<T>(c.v[m], 2 * i + 1)));
    }
    c.v[d] = out;
}

}  // namespace armsvr::rt

#include "recomp/rt_simd_ext.h"

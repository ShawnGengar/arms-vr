#pragma once
// Part 2 of the NEON support (included at the end of rt_simd.h): accumulating/unary operations,
// widening/narrowing, shifts by immediate, permutes, table lookup, structure loads/stores.
namespace armsvr::rt {

namespace op {
struct Aba { template <class T> T operator()(T acc, T a, T b) const { return T(Wide<T>(acc) + Wide<T>(Abd{}(a, b))); } };
struct Mla { template <class T> T operator()(T acc, T a, T b) const { return T(Wide<T>(acc) + Wide<T>(a) * Wide<T>(b)); } };
struct Mls { template <class T> T operator()(T acc, T a, T b) const { return T(Wide<T>(acc) - Wide<T>(a) * Wide<T>(b)); } };
struct Mlal { template <class T> T operator()(T acc, T a, T b) const { return T(UI<T>(acc) + UI<T>(a) * UI<T>(b)); } };
struct Mlsl { template <class T> T operator()(T acc, T a, T b) const { return T(UI<T>(acc) - UI<T>(a) * UI<T>(b)); } };
struct Abal { template <class T> T operator()(T acc, T a, T b) const { return T(UI<T>(acc) + UI<T>(Abd{}(a, b))); } };
struct Bsl { template <class T> T operator()(T d, T n, T m) const { return T((d & n) | (~d & m)); } };
struct Bit { template <class T> T operator()(T d, T n, T m) const { return T(d ^ ((d ^ n) & m)); } };
struct Bif { template <class T> T operator()(T d, T n, T m) const { return T(d ^ ((d ^ n) & ~m)); } };
struct Pmul {
    template <class T> T operator()(T a, T b) const {
        std::uint16_t r = 0;
        for (int i = 0; i < 8; ++i)
            if ((b >> i) & 1) r ^= static_cast<std::uint16_t>(static_cast<std::uint16_t>(a) << i);
        return static_cast<T>(r);
    }
};
struct FMla {
    template <class T> T operator()(T acc, T a, T b) const {
        using F = FpOf<T>;
        return from_fp<F>(fp::muladd(to_fp<F>(acc), to_fp<F>(a), to_fp<F>(b)));
    }
};
struct FMls {
    template <class T> T operator()(T acc, T a, T b) const {
        using F = FpOf<T>;
        return from_fp<F>(fp::muladd(to_fp<F>(acc), -to_fp<F>(a), to_fp<F>(b)));
    }
};
struct Cle { template <class T> T operator()(T a, T b) const { return a <= b ? T(~UI<T>(0)) : T(0); } };
struct Clt { template <class T> T operator()(T a, T b) const { return a < b ? T(~UI<T>(0)) : T(0); } };
template <class O> struct Z { template <class T> T operator()(T a) const { return O{}(a, T(0)); } };  // compare with zero

struct Abs { template <class T> T operator()(T a) const { return a < 0 ? T(UI<T>(0) - UI<T>(a)) : a; } };
struct Neg { template <class T> T operator()(T a) const { return T(UI<T>(0) - UI<T>(a)); } };
struct Sqabs { template <class T> T operator()(T a) const { return saturate<T>(a < 0 ? -static_cast<__int128>(a) : static_cast<__int128>(a)); } };
struct Sqneg { template <class T> T operator()(T a) const { return saturate<T>(-static_cast<__int128>(a)); } };
struct Clz { template <class T> T operator()(T a) const { return T(std::countl_zero(UI<T>(a))); } };
struct Cls {
    template <class T> T operator()(T a) const {
        return T(std::countl_zero(UI<T>(a ^ static_cast<T>(a >> (sizeof(T) * 8 - 1)))) - 1);
    }
};
struct Cnt { template <class T> T operator()(T a) const { return T(std::popcount(UI<T>(a))); } };
struct Not { template <class T> T operator()(T a) const { return T(~a); } };
struct Rbit { template <class T> T operator()(T a) const { return rbit<T>(a); } };

struct FAbs { template <class T> T operator()(T a) const { return T(a & ~(T(1) << (sizeof(T) * 8 - 1))); } };
struct FNeg { template <class T> T operator()(T a) const { return T(a ^ (T(1) << (sizeof(T) * 8 - 1))); } };
struct FSqrt { template <class T> T operator()(T a) const { using F = FpOf<T>; return from_fp<F>(fp::sqrt_(to_fp<F>(a))); } };
struct Frecpe { template <class T> T operator()(T a) const { using F = FpOf<T>; return from_fp<F>(fp::recpe(to_fp<F>(a))); } };
struct Frsqrte { template <class T> T operator()(T a) const { using F = FpOf<T>; return from_fp<F>(fp::rsqrte(to_fp<F>(a))); } };
template <int Mode> struct Frint {
    template <class T> T operator()(T a) const {
        using F = FpOf<T>;
        const F f = to_fp<F>(a);
        if (std::isnan(f)) return from_fp<F>(is_snan(f) ? quieted(f) : f);
        return from_fp<F>(fround(f, Mode));
    }
};
template <bool Signed, int Mode> struct FcvtInt {
    template <class T> T operator()(T a) const {
        using F = FpOf<T>;
        using I = std::conditional_t<Signed, SI<T>, UI<T>>;
        return T(fcvt_int<I>(to_fp<F>(a), Mode));
    }
};
struct Scvtf { template <class T> T operator()(T a) const { using F = FpOf<T>; return from_fp<F>(static_cast<F>(static_cast<SI<T>>(a))); } };
struct Ucvtf { template <class T> T operator()(T a) const { using F = FpOf<T>; return from_fp<F>(static_cast<F>(static_cast<UI<T>>(a))); } };
template <bool Signed> struct FixedToFp {
    int fb;
    template <class T> T operator()(T a) const {
        using F = FpOf<T>;
        const F v = Signed ? static_cast<F>(static_cast<SI<T>>(a)) : static_cast<F>(static_cast<UI<T>>(a));
        return from_fp<F>(std::ldexp(v, -fb));
    }
};
template <bool Signed> struct FpToFixed {
    int fb;
    template <class T> T operator()(T a) const {
        using F = FpOf<T>;
        using I = std::conditional_t<Signed, SI<T>, UI<T>>;
        return T(fcvt_int<I>(std::ldexp(to_fp<F>(a), fb), 3));
    }
};
}  // namespace op

// ---- widening / narrowing ------------------------------------------------------------------------
template <class T> using Dbl = std::conditional_t<
    std::is_signed_v<T>,
    std::conditional_t<sizeof(T) == 1, std::int16_t, std::conditional_t<sizeof(T) == 2, std::int32_t, std::int64_t>>,
    std::conditional_t<sizeof(T) == 1, std::uint16_t, std::conditional_t<sizeof(T) == 2, std::uint32_t, std::uint64_t>>>;

// d = f(wide(Vn half), wide(Vm half)): the half is the low 64 bits (hi = 0) or the high 64 bits (hi = 1).
template <class T, int N, class F> inline void vlong3(GuestContext& c, int d, int n, int m, int hi, F f) {
    using D = Dbl<T>;
    V128 out{};
    for (int i = 0; i < N; ++i)
        vput<D>(out, i, f(static_cast<D>(vget<T>(c.v[n], hi * N + i)), static_cast<D>(vget<T>(c.v[m], hi * N + i))));
    c.v[d] = out;
}
template <class T, int N, class F> inline void vlong3acc(GuestContext& c, int d, int n, int m, int hi, F f) {
    using D = Dbl<T>;
    V128 out{};
    for (int i = 0; i < N; ++i)
        vput<D>(out, i, f(vget<D>(c.v[d], i), static_cast<D>(vget<T>(c.v[n], hi * N + i)),
                          static_cast<D>(vget<T>(c.v[m], hi * N + i))));
    c.v[d] = out;
}
template <class T, int N, class F> inline void vwide3(GuestContext& c, int d, int n, int m, int hi, F f) {  // SADDW/SSUBW
    using D = Dbl<T>;
    V128 out{};
    for (int i = 0; i < N; ++i) vput<D>(out, i, f(vget<D>(c.v[n], i), static_cast<D>(vget<T>(c.v[m], hi * N + i))));
    c.v[d] = out;
}
template <class T, int N, class F> inline void vlong_elem(GuestContext& c, int d, int n, int m, int idx, int hi, F f) {
    using D = Dbl<T>;
    V128 out{};
    const D e = static_cast<D>(vget<T>(c.v[m], idx));
    for (int i = 0; i < N; ++i) vput<D>(out, i, f(static_cast<D>(vget<T>(c.v[n], hi * N + i)), e));
    c.v[d] = out;
}
template <class T, int N, class F> inline void vlong_elem_acc(GuestContext& c, int d, int n, int m, int idx, int hi, F f) {
    using D = Dbl<T>;
    V128 out{};
    const D e = static_cast<D>(vget<T>(c.v[m], idx));
    for (int i = 0; i < N; ++i) vput<D>(out, i, f(vget<D>(c.v[d], i), static_cast<D>(vget<T>(c.v[n], hi * N + i)), e));
    c.v[d] = out;
}
// SADDLP/UADDLP (and SADALP/UADALP with acc): pairwise add of N lanes into N/2 wide lanes.
template <class T, int N> inline void vpairlong(GuestContext& c, int d, int n, bool acc) {
    using D = Dbl<T>;
    V128 out{};
    for (int i = 0; i < N / 2; ++i) {
        D s = static_cast<D>(vget<T>(c.v[n], 2 * i)) + static_cast<D>(vget<T>(c.v[n], 2 * i + 1));
        if (acc) s = static_cast<D>(s + vget<D>(c.v[d], i));
        vput<D>(out, i, s);
    }
    c.v[d] = out;
}
// Narrowing: Vn holds N wide lanes; the result goes to the low half (upper = 0, rest zeroed) or the high half (upper = 1, low half kept).
template <class W> inline V128 narrow_dest(const GuestContext& c, int d, int upper) {
    V128 out{};
    if (upper) out.lo = c.v[d].lo;
    return out;
}
template <class W, int N> inline void vxtn(GuestContext& c, int d, int n, int upper) {
    using Nr = std::conditional_t<sizeof(W) == 2, std::uint8_t, std::conditional_t<sizeof(W) == 4, std::uint16_t, std::uint32_t>>;
    V128 out = narrow_dest<W>(c, d, upper);
    for (int i = 0; i < N; ++i) vput<Nr>(out, upper * N + i, static_cast<Nr>(vget<W>(c.v[n], i)));
    c.v[d] = out;
}
template <class W, int N> inline void vqxtn(GuestContext& c, int d, int n, int upper) {  // W signed = SQXTN, unsigned = UQXTN
    using Nr = std::conditional_t<sizeof(W) == 2, std::conditional_t<std::is_signed_v<W>, std::int8_t, std::uint8_t>,
               std::conditional_t<sizeof(W) == 4, std::conditional_t<std::is_signed_v<W>, std::int16_t, std::uint16_t>,
                                  std::conditional_t<std::is_signed_v<W>, std::int32_t, std::uint32_t>>>;
    V128 out = narrow_dest<W>(c, d, upper);
    for (int i = 0; i < N; ++i) vput<Nr>(out, upper * N + i, op::saturate<Nr>(static_cast<__int128>(vget<W>(c.v[n], i))));
    c.v[d] = out;
}
template <class W, int N> inline void vqxtun(GuestContext& c, int d, int n, int upper) {  // SQXTUN: signed -> unsigned saturate
    using Nr = std::conditional_t<sizeof(W) == 2, std::uint8_t, std::conditional_t<sizeof(W) == 4, std::uint16_t, std::uint32_t>>;
    V128 out = narrow_dest<W>(c, d, upper);
    for (int i = 0; i < N; ++i) vput<Nr>(out, upper * N + i, op::saturate<Nr>(static_cast<__int128>(vget<W>(c.v[n], i))));
    c.v[d] = out;
}
// SSHLL/USHLL/SHLL: widen the low or high half and shift left.
template <class T, int N> inline void vshll(GuestContext& c, int d, int n, int sh, int upper) {  // T unsigned
    using D = Dbl<T>;
    V128 out{};
    for (int i = 0; i < N; ++i) vput<D>(out, i, static_cast<D>(static_cast<D>(vget<T>(c.v[n], upper * N + i)) << sh));
    c.v[d] = out;
}
template <class T, int N> inline void vshll_s(GuestContext& c, int d, int n, int sh, int upper) {  // T signed
    using D = Dbl<T>;
    V128 out{};
    for (int i = 0; i < N; ++i)
        vput<D>(out, i, static_cast<D>(static_cast<std::make_unsigned_t<D>>(static_cast<D>(vget<T>(c.v[n], upper * N + i))) << sh));
    c.v[d] = out;
}
// SHRN/RSHRN: wide lanes >> sh, truncated to narrow lanes.
template <class W, int N> inline void vshrn(GuestContext& c, int d, int n, int sh, int upper, bool round) {
    using Nr = std::conditional_t<sizeof(W) == 2, std::uint8_t, std::conditional_t<sizeof(W) == 4, std::uint16_t, std::uint32_t>>;
    V128 out = narrow_dest<W>(c, d, upper);
    for (int i = 0; i < N; ++i) {
        __int128 v = vget<W>(c.v[n], i);
        if (round) v += static_cast<__int128>(1) << (sh - 1);
        vput<Nr>(out, upper * N + i, static_cast<Nr>(v >> sh));
    }
    c.v[d] = out;
}

// ---- shifts by immediate -------------------------------------------------------------------------
template <class T, int N> inline void vshr(GuestContext& c, int d, int n, int sh, bool round, bool acc) {
    V128 out{};
    for (int i = 0; i < N; ++i) {
        __int128 v = vget<T>(c.v[n], i);
        if (round) v += static_cast<__int128>(1) << (sh - 1);
        T r = static_cast<T>(v >> sh);
        if (acc) r = static_cast<T>(UI<T>(r) + UI<T>(vget<T>(c.v[d], i)));
        vput<T>(out, i, r);
    }
    c.v[d] = out;
}
template <class T, int N> inline void vshl(GuestContext& c, int d, int n, int sh) {
    V128 out{};
    for (int i = 0; i < N; ++i) vput<T>(out, i, static_cast<T>(UI<T>(vget<T>(c.v[n], i)) << sh));
    c.v[d] = out;
}
template <class T, int N> inline void vsli(GuestContext& c, int d, int n, int sh) {
    V128 out{};
    const T keep = static_cast<T>(~(static_cast<T>(~T(0)) << sh));  // low `sh` bits of the destination survive
    for (int i = 0; i < N; ++i)
        vput<T>(out, i, static_cast<T>((vget<T>(c.v[d], i) & keep) | static_cast<T>(vget<T>(c.v[n], i) << sh)));
    c.v[d] = out;
}
template <class T, int N> inline void vsri(GuestContext& c, int d, int n, int sh) {
    V128 out{};
    const T mask = sh >= static_cast<int>(sizeof(T) * 8) ? T(0) : static_cast<T>(static_cast<T>(~T(0)) >> sh);  // bits that come from Vn
    for (int i = 0; i < N; ++i) {
        const T moved = sh >= static_cast<int>(sizeof(T) * 8) ? T(0) : static_cast<T>(vget<T>(c.v[n], i) >> sh);
        vput<T>(out, i, static_cast<T>((vget<T>(c.v[d], i) & ~mask) | moved));
    }
    c.v[d] = out;
}
template <class T, int N> inline void vqshl_imm(GuestContext& c, int d, int n, int sh) {  // SQSHL/UQSHL by immediate
    V128 out{};
    for (int i = 0; i < N; ++i) vput<T>(out, i, op::saturate<T>(static_cast<__int128>(vget<T>(c.v[n], i)) << sh));
    c.v[d] = out;
}

// ---- element moves, immediates, reductions ----------------------------------------------------------
template <class T, int N> inline void dup_elem(GuestContext& c, int d, int n, int idx) {
    const T e = vget<T>(c.v[n], idx);
    V128 out{};
    for (int i = 0; i < N; ++i) vput<T>(out, i, e);
    c.v[d] = out;
}
template <class T, int N> inline void dup_gen(GuestContext& c, int d, T val) {
    V128 out{};
    for (int i = 0; i < N; ++i) vput<T>(out, i, val);
    c.v[d] = out;
}
template <class T> inline void ins_gen(GuestContext& c, int d, int idx, T val) { vput<T>(c.v[d], idx, val); }
template <class T> inline void ins_elem(GuestContext& c, int d, int di, int n, int si) { vput<T>(c.v[d], di, vget<T>(c.v[n], si)); }
inline void vmovi(GuestContext& c, int d, std::uint64_t rep, int q) { c.v[d] = {rep, q ? rep : 0}; }
inline void vmovi2(GuestContext& c, int d, std::uint64_t lo, std::uint64_t hi) { c.v[d] = {lo, hi}; }
template <class F> inline void vmovi_acc(GuestContext& c, int d, std::uint64_t rep, int q, F f) {  // ORR/BIC (vector, immediate)
    V128 out{f(c.v[d].lo, rep), 0};
    if (q) out.hi = f(c.v[d].hi, rep);
    c.v[d] = out;
}
template <class T, int N, class F> inline void vreduce(GuestContext& c, int d, int n, F f) {
    T acc = vget<T>(c.v[n], 0);
    for (int i = 1; i < N; ++i) acc = f(acc, vget<T>(c.v[n], i));
    V128 out{};
    vput<T>(out, 0, acc);
    c.v[d] = out;
}
template <class T, int N> inline void vreduce_long(GuestContext& c, int d, int n) {  // SADDLV/UADDLV
    using D = Dbl<T>;
    D acc = 0;
    for (int i = 0; i < N; ++i) acc = static_cast<D>(acc + static_cast<D>(vget<T>(c.v[n], i)));
    V128 out{};
    vput<D>(out, 0, acc);
    c.v[d] = out;
}
template <class T, class F> inline void vpair_scalar(GuestContext& c, int d, int n, F f) {  // FADDP s/d, Vn.2s/2d
    V128 out{};
    vput<T>(out, 0, f(vget<T>(c.v[n], 0), vget<T>(c.v[n], 1)));
    c.v[d] = out;
}
template <class T, int N, int Group> inline void vrev(GuestContext& c, int d, int n) {  // REV64/REV32/REV16
    constexpr int g = Group / (8 * sizeof(T));
    V128 out{};
    for (int i = 0; i < N; ++i) vput<T>(out, (i / g) * g + (g - 1 - i % g), vget<T>(c.v[n], i));
    c.v[d] = out;
}

// ---- permutes, EXT, table lookup ---------------------------------------------------------------------
template <class T, int N> inline void vzip(GuestContext& c, int d, int n, int m, int part) {
    V128 out{};
    for (int i = 0; i < N / 2; ++i) {
        vput<T>(out, 2 * i, vget<T>(c.v[n], part * (N / 2) + i));
        vput<T>(out, 2 * i + 1, vget<T>(c.v[m], part * (N / 2) + i));
    }
    c.v[d] = out;
}
template <class T, int N> inline void vuzp(GuestContext& c, int d, int n, int m, int part) {
    V128 out{};
    for (int i = 0; i < N / 2; ++i) {
        vput<T>(out, i, vget<T>(c.v[n], 2 * i + part));
        vput<T>(out, N / 2 + i, vget<T>(c.v[m], 2 * i + part));
    }
    c.v[d] = out;
}
template <class T, int N> inline void vtrn(GuestContext& c, int d, int n, int m, int part) {
    V128 out{};
    for (int i = 0; i < N / 2; ++i) {
        vput<T>(out, 2 * i, vget<T>(c.v[n], 2 * i + part));
        vput<T>(out, 2 * i + 1, vget<T>(c.v[m], 2 * i + part));
    }
    c.v[d] = out;
}
inline void vext(GuestContext& c, int d, int n, int m, int imm, int q) {
    std::uint8_t src[32];
    std::memcpy(src, &c.v[n], 16);
    std::memcpy(src + 16, &c.v[m], 16);
    const int size = 8 << q;
    if (!q) {  // 64-bit form: n and m contribute their low 8 bytes
        std::memcpy(src, &c.v[n], 8);
        std::memcpy(src + 8, &c.v[m], 8);
    }
    V128 out{};
    std::memcpy(&out, src + imm, size);
    c.v[d] = out;
}
inline void vtbl(GuestContext& c, int d, int n, int m, int len, int q, int tbx) {
    std::uint8_t table[64];
    for (int r = 0; r < len; ++r) std::memcpy(table + 16 * r, &c.v[(n + r) % 32], 16);
    const int size = 8 << q;
    V128 out{};
    for (int i = 0; i < size; ++i) {
        const std::uint8_t idx = vget<std::uint8_t>(c.v[m], i);
        vput<std::uint8_t>(out, i, idx < 16 * len ? table[idx] : (tbx ? vget<std::uint8_t>(c.v[d], i) : std::uint8_t(0)));
    }
    c.v[d] = out;
}

// ---- structure loads/stores (LD1-LD4, ST1-ST4) -------------------------------------------------------------
// Multiple structures: selem = 1 loads `nregs` consecutive registers; selem > 1 de-interleaves.
template <class T, int N> inline void vld_multi(GuestContext& c, GuestMemory& m, int t, GuestAddr a, int selem, int nregs) {
    constexpr int bytes = N * sizeof(T);
    if (selem == 1) {
        for (int r = 0; r < nregs; ++r) {
            V128 out{};
            std::memcpy(&out, m.host(a + r * bytes), bytes);
            c.v[(t + r) % 32] = out;
        }
        return;
    }
    V128 out[4] = {};
    for (int e = 0; e < N; ++e)
        for (int r = 0; r < selem; ++r) vput<T>(out[r], e, m.read<T>(a + (e * selem + r) * sizeof(T)));
    for (int r = 0; r < selem; ++r) c.v[(t + r) % 32] = out[r];
}
template <class T, int N> inline void vst_multi(GuestContext& c, GuestMemory& m, int t, GuestAddr a, int selem, int nregs) {
    constexpr int bytes = N * sizeof(T);
    if (selem == 1) {
        for (int r = 0; r < nregs; ++r) std::memcpy(m.host(a + r * bytes), &c.v[(t + r) % 32], bytes);
        return;
    }
    for (int e = 0; e < N; ++e)
        for (int r = 0; r < selem; ++r) m.write<T>(a + (e * selem + r) * sizeof(T), vget<T>(c.v[(t + r) % 32], e));
}
template <class T> inline void vld_lane(GuestContext& c, GuestMemory& m, int t, int idx, GuestAddr a, int selem) {
    for (int r = 0; r < selem; ++r) vput<T>(c.v[(t + r) % 32], idx, m.read<T>(a + r * sizeof(T)));
}
template <class T> inline void vst_lane(GuestContext& c, GuestMemory& m, int t, int idx, GuestAddr a, int selem) {
    for (int r = 0; r < selem; ++r) m.write<T>(a + r * sizeof(T), vget<T>(c.v[(t + r) % 32], idx));
}
template <class T, int N> inline void vld_rep(GuestContext& c, GuestMemory& m, int t, GuestAddr a, int selem) {
    for (int r = 0; r < selem; ++r) {
        V128 out{};
        const T e = m.read<T>(a + r * sizeof(T));
        for (int i = 0; i < N; ++i) vput<T>(out, i, e);
        c.v[(t + r) % 32] = out;
    }
}

}  // namespace armsvr::rt

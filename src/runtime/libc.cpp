// C library and C++ ABI imports of main (memory/string functions, float math, static-local guards).
// Guest pointers are untrusted: every access is range-checked and a bad one stops the guest cleanly.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>

#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include "runtime/hle.h"

namespace armsvr {
namespace {

[[noreturn]] void bad(const GuestContext& c, const char* what, GuestAddr a) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "libc: %s with bad guest pointer 0x%llx", what, static_cast<unsigned long long>(a));
    throw GuestStop{buf, c.pc};
}

std::uint8_t* span(GuestContext& c, GuestMemory& m, GuestAddr a, std::uint64_t n, const char* what) {
    if (!m.contains(a, n)) bad(c, what, a);
    return m.host(a);
}

std::uint64_t cstrlen(GuestContext& c, GuestMemory& m, GuestAddr a, std::uint64_t max = ~0ull) {
    std::uint64_t n = 0;
    while (n < max) {
        if (!m.contains(a + n, 1)) bad(c, "string read", a);
        if (*m.host(a + n) == 0) break;
        ++n;
    }
    return n;
}

void set_int(GuestContext& c, int v) { c.x[0] = static_cast<std::uint32_t>(v); }

void f_memcpy(GuestContext& c, GuestMemory& m) {  // also memmove: memmove handles overlap, which covers memcpy
    const GuestAddr d = c.x[0];
    std::memmove(span(c, m, d, c.x[2], "memcpy dst"), span(c, m, c.x[1], c.x[2], "memcpy src"), c.x[2]);
    c.x[0] = d;
}
void f_memset(GuestContext& c, GuestMemory& m) {
    const GuestAddr d = c.x[0];
    std::memset(span(c, m, d, c.x[2], "memset"), static_cast<int>(c.x[1]), c.x[2]);
    c.x[0] = d;
}
void f_memcmp(GuestContext& c, GuestMemory& m) {
    set_int(c, std::memcmp(span(c, m, c.x[0], c.x[2], "memcmp"), span(c, m, c.x[1], c.x[2], "memcmp"), c.x[2]));
}
void f_memchr(GuestContext& c, GuestMemory& m) {
    auto* p = static_cast<std::uint8_t*>(std::memchr(span(c, m, c.x[0], c.x[2], "memchr"), static_cast<int>(c.x[1]), c.x[2]));
    c.x[0] = p ? c.x[0] + static_cast<std::uint64_t>(p - m.host(c.x[0])) : 0;
}
void f_strlen(GuestContext& c, GuestMemory& m) { c.x[0] = cstrlen(c, m, c.x[0]); }
void f_strnlen(GuestContext& c, GuestMemory& m) { c.x[0] = cstrlen(c, m, c.x[0], c.x[1]); }

int cmp(GuestContext& c, GuestMemory& m, bool fold, std::uint64_t max) {
    for (std::uint64_t i = 0; i < max; ++i) {
        int a = *span(c, m, c.x[0] + i, 1, "strcmp"), b = *span(c, m, c.x[1] + i, 1, "strcmp");
        if (fold) a = std::tolower(a), b = std::tolower(b);
        if (a != b) return a - b;
        if (a == 0) return 0;
    }
    return 0;
}
void f_strcmp(GuestContext& c, GuestMemory& m) { set_int(c, cmp(c, m, false, ~0ull)); }
void f_strncmp(GuestContext& c, GuestMemory& m) { set_int(c, cmp(c, m, false, c.x[2])); }
void f_strcasecmp(GuestContext& c, GuestMemory& m) { set_int(c, cmp(c, m, true, ~0ull)); }
void f_strncasecmp(GuestContext& c, GuestMemory& m) { set_int(c, cmp(c, m, true, c.x[2])); }

void f_strcpy(GuestContext& c, GuestMemory& m) {
    const GuestAddr d = c.x[0];
    const std::uint64_t n = cstrlen(c, m, c.x[1]) + 1;
    std::memmove(span(c, m, d, n, "strcpy dst"), m.host(c.x[1]), n);
    c.x[0] = d;
}
void f_strncpy(GuestContext& c, GuestMemory& m) {  // pads with zeros like libc
    const GuestAddr d = c.x[0];
    const std::uint64_t n = c.x[2], len = std::min(cstrlen(c, m, c.x[1], n), n);
    std::uint8_t* out = span(c, m, d, n, "strncpy dst");
    std::memmove(out, span(c, m, c.x[1], len, "strncpy src"), len);
    std::memset(out + len, 0, n - len);
    c.x[0] = d;
}
void f_strcat(GuestContext& c, GuestMemory& m) {
    const GuestAddr d = c.x[0], end = d + cstrlen(c, m, d);
    const std::uint64_t n = cstrlen(c, m, c.x[1]) + 1;
    std::memmove(span(c, m, end, n, "strcat dst"), m.host(c.x[1]), n);
    c.x[0] = d;
}
void f_strncat(GuestContext& c, GuestMemory& m) {
    const GuestAddr d = c.x[0], end = d + cstrlen(c, m, d);
    const std::uint64_t n = cstrlen(c, m, c.x[1], c.x[2]);
    std::uint8_t* out = span(c, m, end, n + 1, "strncat dst");
    std::memmove(out, m.host(c.x[1]), n);
    out[n] = 0;
    c.x[0] = d;
}
void f_strchr(GuestContext& c, GuestMemory& m) {
    const std::uint64_t n = cstrlen(c, m, c.x[0]);
    const int ch = static_cast<char>(c.x[1]);
    for (std::uint64_t i = 0; i <= n; ++i)
        if (static_cast<char>(*m.host(c.x[0] + i)) == ch) return void(c.x[0] += i);
    c.x[0] = 0;
}
void f_strrchr(GuestContext& c, GuestMemory& m) {
    const std::uint64_t n = cstrlen(c, m, c.x[0]);
    const int ch = static_cast<char>(c.x[1]);
    for (std::uint64_t i = n + 1; i-- > 0;)
        if (static_cast<char>(*m.host(c.x[0] + i)) == ch) return void(c.x[0] += i);
    c.x[0] = 0;
}
void f_strstr(GuestContext& c, GuestMemory& m) {
    const std::uint64_t hn = cstrlen(c, m, c.x[0]), nn = cstrlen(c, m, c.x[1]);
    const std::uint8_t *h = m.host(c.x[0]), *n = m.host(c.x[1]);
    const std::uint8_t* p = std::search(h, h + hn, n, n + nn);  // empty needle matches at 0, like strstr
    c.x[0] = p == h + hn && nn ? 0 : c.x[0] + static_cast<std::uint64_t>(p - h);
}

void f_toupper(GuestContext& c, GuestMemory&) { set_int(c, std::toupper(static_cast<int>(c.x[0]) & 0xFF)); }
void f_tolower(GuestContext& c, GuestMemory&) { set_int(c, std::tolower(static_cast<int>(c.x[0]) & 0xFF)); }
void f_isalnum(GuestContext& c, GuestMemory&) { set_int(c, std::isalnum(static_cast<int>(c.x[0]) & 0xFF) != 0); }
void f_isxdigit(GuestContext& c, GuestMemory&) { set_int(c, std::isxdigit(static_cast<int>(c.x[0]) & 0xFF) != 0); }
void f_atoi(GuestContext& c, GuestMemory& m) {
    cstrlen(c, m, c.x[0]);  // validates the whole string
    set_int(c, std::atoi(reinterpret_cast<const char*>(m.host(c.x[0]))));
}

// float math: argument in s0 (and s1), result in s0
#define ARMSVR_MATH1(NAME, EXPR) void NAME(GuestContext& c, GuestMemory&) { const float a = c.s(0); c.set_s(0, EXPR); }
#define ARMSVR_MATH2(NAME, EXPR) void NAME(GuestContext& c, GuestMemory&) { const float a = c.s(0), b = c.s(1); c.set_s(0, EXPR); }
ARMSVR_MATH1(f_sinf, std::sin(a))
ARMSVR_MATH1(f_cosf, std::cos(a))
ARMSVR_MATH1(f_tanf, std::tan(a))
ARMSVR_MATH1(f_asinf, std::asin(a))
ARMSVR_MATH1(f_acosf, std::acos(a))
ARMSVR_MATH1(f_atanf, std::atan(a))
ARMSVR_MATH1(f_expf, std::exp(a))
ARMSVR_MATH1(f_exp2f, std::exp2(a))
ARMSVR_MATH1(f_logf, std::log(a))
ARMSVR_MATH1(f_log10f, std::log10(a))
ARMSVR_MATH1(f_sqrtf, std::sqrt(a))
ARMSVR_MATH2(f_atan2f, std::atan2(a, b))
ARMSVR_MATH2(f_powf, std::pow(a, b))
ARMSVR_MATH2(f_fmodf, std::fmod(a, b))
void f_ldexpf(GuestContext& c, GuestMemory&) { c.set_s(0, std::ldexp(c.s(0), static_cast<int>(c.x[0]))); }
#undef ARMSVR_MATH1
#undef ARMSVR_MATH2

constexpr GuestAddr kErrno = 0xC'1000'0000;
void f_errno_location(GuestContext& c, GuestMemory& m) {
    m.commit(kErrno, 0x1000);
    c.x[0] = kErrno;
}
void f_getenv(GuestContext& c, GuestMemory&) { c.x[0] = 0; }  // no environment on the console
void nop(GuestContext&, GuestMemory&) {}
// shortcut: single guest thread, so a guard is "initialised" or not; add a lock when guest threads run in parallel.
// Thread-safe function-local statics (Itanium ABI guard: byte 0 = initialised, byte 1 = being initialised).
// One thread runs the initialiser; others that reach the same guard wait for it. A guard already in progress by the
// calling thread is a recursive initialisation: undefined in C++, stops here.
std::mutex g_guard_lock;
std::condition_variable g_guard_cv;
std::unordered_map<GuestAddr, std::thread::id> g_guard_owner;
void f_guard_acquire(GuestContext& c, GuestMemory& m) {
    const GuestAddr g = c.x[0];
    if (!m.contains(g, 8)) bad(c, "__cxa_guard_acquire", g);
    std::unique_lock<std::mutex> lk(g_guard_lock);
    for (;;) {
        if (*m.host(g) != 0) return set_int(c, 0);  // initialised
        const auto it = g_guard_owner.find(g);
        if (it == g_guard_owner.end()) break;
        if (it->second == std::this_thread::get_id()) throw GuestStop{"__cxa_guard_acquire: recursive initialisation of a static", c.x[30]};
        g_guard_cv.wait(lk);
    }
    g_guard_owner[g] = std::this_thread::get_id();
    set_int(c, 1);
}
void f_guard_release(GuestContext& c, GuestMemory& m) {
    if (!m.contains(c.x[0], 8)) bad(c, "__cxa_guard_release", c.x[0]);
    std::lock_guard<std::mutex> lk(g_guard_lock);
    *m.host(c.x[0]) = 1;
    g_guard_owner.erase(c.x[0]);
    g_guard_cv.notify_all();
}
void f_guard_abort(GuestContext& c, GuestMemory&) {  // the initialiser threw: let the next thread try
    std::lock_guard<std::mutex> lk(g_guard_lock);
    g_guard_owner.erase(c.x[0]);
    g_guard_cv.notify_all();
}
[[noreturn]] void f_abort(GuestContext& c, GuestMemory&) { throw GuestStop{"guest called abort/quick_exit", c.x[30]}; }
[[noreturn]] void f_pure_virtual(GuestContext& c, GuestMemory&) { throw GuestStop{"pure virtual function called", c.x[30]}; }

}  // namespace

void register_libc(HleTable& t) {
    for (const char* n : {"memcpy", "memmove"}) t.add(n, f_memcpy);
    t.add("memset", f_memset);
    t.add("memcmp", f_memcmp);
    t.add("memchr", f_memchr);
    t.add("strlen", f_strlen);
    t.add("strnlen", f_strnlen);
    t.add("strcmp", f_strcmp);
    t.add("strncmp", f_strncmp);
    t.add("strcasecmp", f_strcasecmp);
    t.add("strncasecmp", f_strncasecmp);
    t.add("strcpy", f_strcpy);
    t.add("strncpy", f_strncpy);
    t.add("strcat", f_strcat);
    t.add("strncat", f_strncat);
    t.add("strchr", f_strchr);
    t.add("strrchr", f_strrchr);
    t.add("strstr", f_strstr);
    t.add("toupper", f_toupper);
    t.add("tolower", f_tolower);
    t.add("isalnum", f_isalnum);
    t.add("isxdigit", f_isxdigit);
    t.add("atoi", f_atoi);
    t.add("sinf", f_sinf);
    t.add("cosf", f_cosf);
    t.add("tanf", f_tanf);
    t.add("asinf", f_asinf);
    t.add("acosf", f_acosf);
    t.add("atanf", f_atanf);
    t.add("expf", f_expf);
    t.add("exp2f", f_exp2f);
    t.add("logf", f_logf);
    t.add("log10f", f_log10f);
    t.add("sqrtf", f_sqrtf);
    t.add("atan2f", f_atan2f);
    t.add("powf", f_powf);
    t.add("fmodf", f_fmodf);
    t.add("ldexpf", f_ldexpf);
    t.add("__errno_location", f_errno_location);
    t.add("getenv", f_getenv);
    t.add("__cxa_guard_acquire", f_guard_acquire);
    t.add("__cxa_guard_release", f_guard_release);
    t.add("__cxa_guard_abort", f_guard_abort);
    t.add("__nnmusl_init_dso", nop);
    t.add("__nnmusl_fini_dso", nop);
    for (const char* n : {"abort", "quick_exit"}) t.add(n, f_abort);
    t.add("__cxa_pure_virtual", f_pure_virtual);
}

}  // namespace armsvr

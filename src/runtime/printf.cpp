// printf family (snprintf, sprintf, vsnprintf, nn::util::SNPrintf/VSNPrintf) for guest calls.
// Arguments come either straight from registers/stack (variadic call) or from an AAPCS64 va_list
// struct in guest memory; each conversion is rendered by the host snprintf.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <optional>
#include <string>

#include "runtime/hle.h"
#include "runtime/printf.h"

namespace armsvr {
namespace {

// AAPCS64 argument cursor. In register mode the n-th integer/FP argument lives in x<n>/v<n> and
// the rest on the stack at sp; in va_list mode the cursor follows the guest's __va_list struct.
class Args {
public:
    // Variadic call: `first_int` = number of fixed integer arguments already consumed (x0..).
    Args(GuestContext& c, GuestMemory& m, int first_int) : c_(c), m_(m), gi_(first_int), stack_(c.sp) {}
    // va_list: { void* stack; void* gr_top; void* vr_top; int gr_offs; int vr_offs; }
    Args(GuestContext& c, GuestMemory& m, GuestAddr va_list) : c_(c), m_(m), va_(va_list) {
        if (!m.contains(va_list, 32)) throw GuestStop{"printf: bad va_list pointer", c.pc};
    }

    std::uint64_t next_int() {
        if (va_) {
            std::int32_t gr = m_.read<std::int32_t>(*va_ + 24);
            if (gr < 0) {
                const GuestAddr a = m_.read<std::uint64_t>(*va_ + 8) + gr;
                m_.write<std::int32_t>(*va_ + 24, gr + 8);
                return load(a);
            }
            return from_stack();
        }
        if (gi_ < 8) return c_.x[gi_++];
        return from_stack();
    }
    double next_double() {
        std::uint64_t bits;
        if (va_) {
            std::int32_t vr = m_.read<std::int32_t>(*va_ + 28);
            if (vr < 0) {
                const GuestAddr a = m_.read<std::uint64_t>(*va_ + 16) + vr;
                m_.write<std::int32_t>(*va_ + 28, vr + 16);
                bits = load(a);
            } else {
                bits = from_stack();
            }
        } else if (fi_ < 8) {
            bits = c_.v[fi_++].lo;
        } else {
            bits = from_stack();
        }
        double d;
        std::memcpy(&d, &bits, 8);
        return d;
    }

private:
    std::uint64_t load(GuestAddr a) {
        if (!m_.contains(a, 8)) throw GuestStop{"printf: argument outside guest memory", c_.pc};
        return m_.read<std::uint64_t>(a);
    }
    std::uint64_t from_stack() {
        GuestAddr a;
        if (va_) {
            a = m_.read<std::uint64_t>(*va_);
            m_.write<std::uint64_t>(*va_, a + 8);
        } else {
            a = stack_;
            stack_ += 8;
        }
        return load(a);
    }

    GuestContext& c_;
    GuestMemory& m_;
    int gi_ = 0, fi_ = 0;
    GuestAddr stack_ = 0;
    std::optional<GuestAddr> va_;
};

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) out += static_cast<char>(cp);
    else if (cp < 0x800) out += static_cast<char>(0xC0 | cp >> 6), out += static_cast<char>(0x80 | (cp & 0x3F));
    else if (cp < 0x10000) out += static_cast<char>(0xE0 | cp >> 12), out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)), out += static_cast<char>(0x80 | (cp & 0x3F));
    else out += static_cast<char>(0xF0 | cp >> 18), out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)), out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)), out += static_cast<char>(0x80 | (cp & 0x3F));
}
// %ls / %S: a wide string. The SDK's wchar_t is 32-bit, but the game also passes UTF-16 text (char16_t); a 32-bit
// "character" above U+10FFFF means the buffer is UTF-16 (ASCII text then reads as 0x00420041...).
std::string wide_to_utf8(GuestMemory& m, GuestAddr p) {
    bool utf16 = false;
    for (std::uint32_t i = 0; i < 64 && m.contains(p + i * 4, 4); ++i) {
        const std::uint32_t v = m.read<std::uint32_t>(p + i * 4);
        if (!v) break;
        if (v > 0x10FFFF) { utf16 = true; break; }
    }
    std::string out;
    for (std::uint32_t i = 0; i < 2048; ++i) {
        if (utf16) {
            if (!m.contains(p + i * 2, 2)) break;
            std::uint32_t v = m.read<std::uint16_t>(p + i * 2);
            if (!v) break;
            if (v >= 0xD800 && v < 0xDC00 && m.contains(p + i * 2 + 2, 2)) {
                const std::uint32_t lo = m.read<std::uint16_t>(p + i * 2 + 2);
                v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00), ++i;
            }
            append_utf8(out, v);
        } else {
            if (!m.contains(p + i * 4, 4)) break;
            const std::uint32_t v = m.read<std::uint32_t>(p + i * 4);
            if (!v) break;
            append_utf8(out, v);
        }
    }
    return out;
}

std::string format(GuestContext& c, GuestMemory& m, GuestAddr fmt_addr, Args& args) {
    const std::string fmt = m.read_cstr(fmt_addr, 4096);
    std::string out;
    for (std::size_t i = 0; i < fmt.size(); ++i) {
        if (fmt[i] != '%') {
            out += fmt[i];
            continue;
        }
        std::string spec = "%";
        ++i;
        while (i < fmt.size() && std::string("-+ #0").find(fmt[i]) != std::string::npos) spec += fmt[i++];
        auto number = [&] {  // width or precision: digits or '*'
            if (i < fmt.size() && fmt[i] == '*') {
                spec += std::to_string(static_cast<std::int32_t>(args.next_int()));
                ++i;
            }
            while (i < fmt.size() && std::isdigit(static_cast<unsigned char>(fmt[i]))) spec += fmt[i++];
        };
        number();
        if (i < fmt.size() && fmt[i] == '.') {
            spec += fmt[i++];
            number();
        }
        int len = 0;  // 0 int, 1 long/long long/size_t/..., -1 short, -2 char
        for (; i < fmt.size() && std::string("hlzjtL").find(fmt[i]) != std::string::npos; ++i) {
            if (fmt[i] == 'h') len = len == -1 ? -2 : -1;
            else len = 1;
        }
        if (i >= fmt.size()) break;
        const char conv = fmt[i];
        char buf[512];
        switch (conv) {
            case '%': out += '%'; break;
            case 'd': case 'i': {
                std::int64_t v = static_cast<std::int64_t>(args.next_int());
                v = len == 1 ? v : len == -1 ? static_cast<std::int16_t>(v) : len == -2 ? static_cast<std::int8_t>(v) : static_cast<std::int32_t>(v);
                std::snprintf(buf, sizeof buf, (spec + "lld").c_str(), static_cast<long long>(v));
                out += buf;
                break;
            }
            case 'u': case 'x': case 'X': case 'o': {
                std::uint64_t v = args.next_int();
                v = len == 1 ? v : len == -1 ? static_cast<std::uint16_t>(v) : len == -2 ? static_cast<std::uint8_t>(v) : static_cast<std::uint32_t>(v);
                std::snprintf(buf, sizeof buf, (spec + "ll" + conv).c_str(), static_cast<unsigned long long>(v));
                out += buf;
                break;
            }
            case 'c': out += static_cast<char>(args.next_int()); break;
            case 'S': len = 1; [[fallthrough]];
            case 's': {
                const GuestAddr p = args.next_int();
                const std::string s = !p ? "(null)" : len == 1 ? wide_to_utf8(m, p) : m.read_cstr(p, 4096);
                std::snprintf(buf, sizeof buf, (spec + "s").c_str(), s.c_str());
                out += buf;
                break;
            }
            case 'p': {
                std::snprintf(buf, sizeof buf, "0x%llx", static_cast<unsigned long long>(args.next_int()));
                out += buf;
                break;
            }
            case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A': {
                const double d = args.next_double();
                std::snprintf(buf, sizeof buf, (spec + conv).c_str(), d);
                out += buf;
                break;
            }
            default:
                throw GuestStop{std::string("printf: unsupported conversion %") + conv, c.pc};
        }
    }
    return out;
}

// Writes at most size-1 characters plus NUL; returns the length the full result would have (C99).
void emit(GuestContext& c, GuestMemory& m, GuestAddr buf, std::uint64_t size, const std::string& s) {
    if (size) {
        const std::uint64_t n = std::min<std::uint64_t>(size - 1, s.size());
        if (!m.contains(buf, n + 1)) throw GuestStop{"printf: output buffer outside guest memory", c.pc};
        std::memcpy(m.host(buf), s.data(), n);
        m.host(buf)[n] = 0;
    }
    c.x[0] = static_cast<std::uint32_t>(s.size());
}

void f_snprintf(GuestContext& c, GuestMemory& m) {  // (buf, size, fmt, ...)
    Args a(c, m, 3);
    emit(c, m, c.x[0], c.x[1], format(c, m, c.x[2], a));
}
void f_vsnprintf(GuestContext& c, GuestMemory& m) {  // (buf, size, fmt, va_list)
    Args a(c, m, static_cast<GuestAddr>(c.x[3]));
    emit(c, m, c.x[0], c.x[1], format(c, m, c.x[2], a));
}
void f_sprintf(GuestContext& c, GuestMemory& m) {  // (buf, fmt, ...): unbounded, so cap at the end of guest memory
    Args a(c, m, 2);
    const std::string s = format(c, m, c.x[1], a);
    emit(c, m, c.x[0], s.size() + 1, s);
}

}  // namespace

std::string guest_printf(GuestContext& c, GuestMemory& m, GuestAddr fmt_addr, int fixed_int_args) {
    Args a(c, m, fixed_int_args);
    return format(c, m, fmt_addr, a);
}

void register_printf(HleTable& t) {
    t.add("snprintf", f_snprintf);
    t.add("_ZN2nn4util8SNPrintfEPcmPKcz", f_snprintf);
    t.add("vsnprintf", f_vsnprintf);
    t.add("_ZN2nn4util9VSNPrintfEPcmPKcSt9__va_list", f_vsnprintf);
    t.add("sprintf", f_sprintf);
}

}  // namespace armsvr

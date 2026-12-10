// Out-of-line support for recompiled code (declared in recomp/rt.h).
#include <chrono>
#include <cstdio>

#include "recomp/rt.h"
#include "runtime/dispatch.h"

namespace armsvr::rt {
namespace {

[[noreturn]] void stop(GuestContext& c, GuestAddr pc, const char* fmt, unsigned long long a, unsigned long long b) {
    char buf[160];
    std::snprintf(buf, sizeof buf, fmt, a, b);
    c.pc = pc;
    throw GuestStop{buf, pc};
}

// System register encodings: op0:op1:CRn:CRm:op2.
constexpr std::uint32_t kNZCV = 0xDA10, kFPCR = 0xDA20, kFPSR = 0xDA21, kDCZID = 0xD807;
constexpr std::uint32_t kTPIDR = 0xDE82, kTPIDRRO = 0xDE83, kCNTFRQ = 0xDF00, kCNTPCT = 0xDF01, kCNTVCT = 0xDF02;
constexpr std::uint64_t kTickHz = 19'200'000;

std::uint64_t ticks() {
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now().time_since_epoch()).count();
    return static_cast<std::uint64_t>(ns) / 1000 * kTickHz / 1'000'000;
}

}  // namespace

void call(GuestContext& c, GuestMemory&, GuestAddr target) { Dispatcher::active()->call(target, c); }

void unimplemented_insn(GuestContext& c, GuestAddr pc, std::uint32_t opcode) {
    stop(c, pc, "unimplemented instruction %08llx at 0x%llx", opcode, pc);
}
void svc(GuestContext& c, GuestAddr pc, std::uint32_t imm) { stop(c, pc, "svc #0x%llx at 0x%llx (syscalls belong to the SDK)", imm, pc); }
void brk(GuestContext& c, GuestAddr pc, std::uint32_t imm) { stop(c, pc, "brk #0x%llx at 0x%llx (guest assertion)", imm, pc); }
void fell_off(GuestContext& c, GuestAddr end) { stop(c, end, "execution ran past the end of a function (0x%llx)", end, 0); }

std::uint64_t sysreg_read(GuestContext& c, GuestAddr pc, std::uint32_t enc) {
    switch (enc) {
        case kNZCV: return c.nzcv;
        case kFPCR: return c.fpcr;
        case kFPSR: return c.fpsr;
        case kTPIDR: return c.tpidr_el0;
        case kTPIDRRO: return c.tpidrro_el0;
        case kDCZID: return 1u << 4;  // DZP: DC ZVA prohibited
        case kCNTFRQ: return kTickHz;
        case kCNTPCT:
        case kCNTVCT: return ticks();
        default: stop(c, pc, "mrs of unsupported system register 0x%llx at 0x%llx", enc, pc);
    }
}

void sysreg_write(GuestContext& c, GuestAddr pc, std::uint32_t enc, std::uint64_t v) {
    switch (enc) {
        case kNZCV: c.nzcv = static_cast<std::uint32_t>(v) & 0xF0000000u; return;
        case kFPCR: c.fpcr = static_cast<std::uint32_t>(v); return;
        case kFPSR: c.fpsr = static_cast<std::uint32_t>(v); return;
        case kTPIDR: c.tpidr_el0 = v; return;
        default: stop(c, pc, "msr to unsupported system register 0x%llx at 0x%llx", enc, pc);
    }
}

}  // namespace armsvr::rt

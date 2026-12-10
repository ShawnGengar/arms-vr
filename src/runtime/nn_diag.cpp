// nn::diag: logging and assertions. Log lines go to stderr; an abort/assertion stops the guest with the
// message the game gave (file, line, expression), which is the most useful thing to know when bring-up fails.
#include <cstdio>

#include "runtime/hle.h"
#include "runtime/printf.h"

namespace armsvr {
namespace {

void nop(GuestContext&, GuestMemory&) {}
void ret_false(GuestContext& c, GuestMemory&) { c.x[0] = 0; }

// void LogImpl(const LogMetaData&, const char* fmt, ...)
void log_impl(GuestContext& c, GuestMemory& m) {
    const std::string s = guest_printf(c, m, c.x[1], 2);
    std::fprintf(stderr, "[guest log] %s%s", s.c_str(), !s.empty() && s.back() == '\n' ? "" : "\n");
}
// void PutImpl(const LogMetaData&, const char* text, size_t length)
void put_impl(GuestContext& c, GuestMemory& m) {
    if (!m.contains(c.x[1], c.x[2])) return;
    std::fwrite(m.host(c.x[1]), 1, c.x[2], stderr);
}

std::string where(GuestMemory& m, GuestAddr expr, GuestAddr func, GuestAddr file, std::int64_t line) {
    auto s = [&](GuestAddr a) { return a ? m.read_cstr(a, 256) : std::string("?"); };
    return s(file) + ":" + std::to_string(line) + " in " + s(func) + " (" + s(expr) + ")";
}
// void OnAssertionFailure(AssertionType, const char* expr, const char* func, const char* file, int line)
void on_assertion_failure(GuestContext& c, GuestMemory& m) {
    throw GuestStop{"guest assertion failed at " + where(m, c.x[1], c.x[2], c.x[3], static_cast<std::int32_t>(c.x[4])), c.x[30]};
}
// void AbortImpl(const char* expr, const char* func, const char* file, int line [, const Result*, const char* fmt, ...])
void abort_impl(GuestContext& c, GuestMemory& m) {
    throw GuestStop{"guest abort at " + where(m, c.x[0], c.x[1], c.x[2], static_cast<std::int32_t>(c.x[3])), c.x[30]};
}

}  // namespace

void register_nn_diag(HleTable& t) {
    t.add("_ZN2nn4diag6detail7LogImplERKNS0_11LogMetaDataEPKcz", log_impl);
    t.add("_ZN2nn4diag6detail7PutImplERKNS0_11LogMetaDataEPKcm", put_impl);
    t.add("_ZN2nn4diag6detail18OnAssertionFailureENS0_13AssertionTypeEPKcS4_S4_i", on_assertion_failure);
    t.add("_ZN2nn4diag6detail9AbortImplEPKcS3_S3_i", abort_impl);
    t.add("_ZN2nn4diag6detail9AbortImplEPKcS3_S3_iPKNS_6ResultES3_z", abort_impl);
    t.add("_ZN2nn4diag18IsDebuggerAttachedEv", ret_false);
    t.add("_ZN2nn4diag29InitializeAbortObserverHolderEPNS0_19AbortObserverHolderEPFvRKNS0_9AbortInfoEE", nop);
    t.add("_ZN2nn4diag21RegisterAbortObserverEPNS0_19AbortObserverHolderE", nop);
    t.add("_ZN2nn4diag12GetBacktraceEPmi", ret_false);  // no frames
    t.add("_ZN2nn4diag13GetSymbolSizeEm", ret_false);   // no symbol information
    t.add("_ZN2nn4diag13GetSymbolNameEPcmm", ret_false);
}

}  // namespace armsvr

// nn::err: error reporting. The game builds ErrorResultVariant objects and ApplicationErrorArgs when
// something fails; on a PC there is no system error applet, so they are plain data holders here.
#include "runtime/hle.h"

namespace armsvr {
namespace {

// shortcut: constructors leave the object untouched. Guest memory is zero when first committed, which
// matches a default-constructed variant; fill real fields once code that reads them shows up.
void ctor_nop(GuestContext&, GuestMemory&) {}

// ErrorCode { uint32 category; uint32 number; } is returned by value in x0. The SDK treats category 0 as
// "no error code"; shortcut: number 0 is assumed for the invalid value (check when a caller prints it).
void invalid_error_code(GuestContext& c, GuestMemory&) { c.x[0] = 0; }

// Everything else in nn::err (ApplicationErrorArg setters, ErrorResultVariant conversions, ErrorCode::IsValid)
// returns 0 / does nothing. The Show* calls are real failures of the game: say so, then carry on.
void err_call(GuestContext& c, GuestMemory&, const std::string& name) {
    if (name.find("ShowError") != std::string::npos || name.find("ShowApplicationError") != std::string::npos)
        log("the game raised an error dialog: %s (x0=0x%llx x1=0x%llx), from 0x%llx", name.c_str(), static_cast<unsigned long long>(c.x[0]),
            static_cast<unsigned long long>(c.x[1]), static_cast<unsigned long long>(c.x[30]));
    c.x[0] = 0;
}

}  // namespace

void register_nn_err(HleTable& t) {
    t.add_prefix("_ZN2nn3err", err_call);
    t.add_prefix("_ZNK2nn3err", err_call);
    t.add("_ZN2nn3err9ErrorCode19GetInvalidErrorCodeEv", invalid_error_code);
    t.add("_ZN2nn3err18ErrorResultVariantC1Ev", ctor_nop);
}

}  // namespace armsvr

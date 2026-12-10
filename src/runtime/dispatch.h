#pragma once
// Resolves guest branch targets (BL to non-recompiled targets, BLR/BR, vtable calls) to host code.
// Priority: VR/debug overrides > HLE thunks > recompiled functions.
#include <span>
#include <unordered_map>
#include <vector>

#include "runtime/hle.h"

namespace armsvr {

class Dispatcher {
public:
    // `recompiled` must be sorted by address (recompiled_functions() from the generated table).
    Dispatcher(GuestMemory& mem, HleTable& hle, std::span<const RecompEntry> recompiled = {});
    ~Dispatcher();

    // Replace a game function; the override can still run the game code with call_original().
    void set_override(GuestAddr game_fn, GuestFn fn);

    void call(GuestAddr target, GuestContext& ctx);           // used by recompiled code and hooks
    void call_original(GuestAddr target, GuestContext& ctx);  // skips overrides
    GuestFn lookup_recompiled(GuestAddr target) const;        // nullptr if not recompiled

    GuestMemory& memory() { return mem_; }
    static Dispatcher* active();  // the dispatcher rt::call uses (last one constructed)

private:
    GuestMemory& mem_;
    HleTable& hle_;
    std::span<const RecompEntry> recompiled_;
    GuestAddr lut_base_ = 0, lut_end_ = 0;
    std::vector<GuestFn> lut_;
    std::unordered_map<GuestAddr, GuestFn> overrides_;
    bool has_thunk_override_ = false;
};

}  // namespace armsvr

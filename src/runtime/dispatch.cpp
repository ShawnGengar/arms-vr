#include "runtime/dispatch.h"

#include <algorithm>
#include <cstdio>

namespace armsvr {
namespace {
Dispatcher* g_active = nullptr;
}

Dispatcher::Dispatcher(GuestMemory& mem, HleTable& hle, std::span<const RecompEntry> recompiled)
    : mem_(mem), hle_(hle), recompiled_(recompiled) {
    if (!recompiled_.empty()) {
        const GuestAddr first = recompiled_.front().addr, last = recompiled_.back().addr;
        if ((first & 3) == 0 && last >= first && (last - first) <= (64ull << 20)) {
            lut_base_ = first;
            lut_end_ = last + 4;
            lut_.assign((lut_end_ - lut_base_) >> 2, nullptr);
            for (const RecompEntry& e : recompiled_)
                if ((e.addr & 3) == 0 && e.addr >= lut_base_ && e.addr < lut_end_)
                    lut_[(e.addr - lut_base_) >> 2] = e.fn;
        }
    }
    g_active = this;
}

Dispatcher::~Dispatcher() {
    if (g_active == this) g_active = nullptr;
}

Dispatcher* Dispatcher::active() { return g_active; }

void Dispatcher::set_override(GuestAddr game_fn, GuestFn fn) {
    overrides_[game_fn] = fn;
    if (hle_.is_thunk(game_fn)) has_thunk_override_ = true;
    else if (!lut_.empty() && game_fn >= lut_base_ && game_fn < lut_end_ && (game_fn & 3) == 0)
        lut_[(game_fn - lut_base_) >> 2] = fn;
}

GuestFn Dispatcher::lookup_recompiled(GuestAddr target) const {
    auto it = std::lower_bound(recompiled_.begin(), recompiled_.end(), target,
                               [](const RecompEntry& e, GuestAddr a) { return e.addr < a; });
    return it != recompiled_.end() && it->addr == target ? it->fn : nullptr;
}

void Dispatcher::call(GuestAddr target, GuestContext& ctx) {
    if (hle_.is_thunk(target)) {
        if (has_thunk_override_)
            if (auto it = overrides_.find(target); it != overrides_.end()) return it->second(ctx, mem_);
        return hle_.call(target, ctx, mem_);
    }
    if (!lut_.empty()) {
        if (target >= lut_base_ && target < lut_end_ && (target & 3) == 0)
            if (GuestFn fn = lut_[(target - lut_base_) >> 2]) return fn(ctx, mem_);
        if (!overrides_.empty())
            if (auto it = overrides_.find(target); it != overrides_.end()) return it->second(ctx, mem_);
    } else {
        if (!overrides_.empty())
            if (auto it = overrides_.find(target); it != overrides_.end()) return it->second(ctx, mem_);
        if (GuestFn fn = lookup_recompiled(target)) return fn(ctx, mem_);
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, "no host code for guest address 0x%llx", static_cast<unsigned long long>(target));
    throw GuestStop{buf, ctx.pc};
}

void Dispatcher::call_original(GuestAddr target, GuestContext& ctx) {
    if (hle_.is_thunk(target)) return hle_.call(target, ctx, mem_);
    if (GuestFn fn = lookup_recompiled(target)) return fn(ctx, mem_);
    // A missing target means the slice does not contain it (or the recompiler missed an entry):
    // stop with the address so it can be added (recomp.py --extra / --max-funcs), never guess.
    char buf[96];
    std::snprintf(buf, sizeof buf, "no host code for guest address 0x%llx", static_cast<unsigned long long>(target));
    throw GuestStop{buf, ctx.pc};
}

}  // namespace armsvr

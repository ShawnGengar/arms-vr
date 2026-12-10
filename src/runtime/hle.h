#pragma once
// High-level emulation of the Switch SDK: every imported symbol (nn::*, nvn*, libc) becomes a
// "thunk" - a fake guest address in a reserved range - so the guest can store and call it like
// any function pointer (GOT cells, nvn proc tables, vtables). The dispatcher routes thunk calls here.
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "recomp/recompiled.h"

namespace armsvr {

class HleTable {
public:
    static constexpr GuestAddr kThunkBase = 0xF'0000'0000;  // 60 GiB: inside the reserve, never committed
    static constexpr GuestAddr kThunkStride = 4;

    // Registers (or replaces) an implementation. Same name -> same thunk address.
    GuestAddr add(const std::string& name, GuestFn fn);
    // Same, for a handler shared by a whole family of imports: it receives the name of the import being called.
    using NamedFn = void (*)(GuestContext&, GuestMemory&, const std::string& name);
    GuestAddr add_named(const std::string& name, NamedFn fn);
    // Handler for every import whose name starts with `prefix` and that nobody registered explicitly (a whole SDK
    // namespace answered the same way, e.g. "neutral": returns 0). Applied when the loader resolves the import.
    void add_prefix(const std::string& prefix, NamedFn fn) { prefixes_.emplace_back(prefix, fn); }
    // Thunk for `name`; registers a logging "unimplemented" stub if nobody implemented it.
    GuestAddr resolve(const std::string& name);
    GuestAddr find(const std::string& name) const;  // 0 if absent

    bool is_thunk(GuestAddr a) const {
        return a >= kThunkBase && a < kThunkBase + entries_.size() * kThunkStride && a % kThunkStride == 0;
    }
    bool implemented(GuestAddr thunk) const { return entries_[index(thunk)].fn || entries_[index(thunk)].named; }
    const std::string& name(GuestAddr thunk) const { return entries_[index(thunk)].name; }
    void call(GuestAddr thunk, GuestContext& ctx, GuestMemory& mem);

    // true: calling an unimplemented import throws GuestStop (used when running the game);
    // false: log once and return 0 (tests, exploratory runs).
    bool stop_on_unimplemented = false;
    // Non-empty: log every call to an import whose name starts with this prefix (e.g. "nvn"; "*" = all), with x0-x3.
    std::string trace_prefix;
    // Entries added while this is set run under that mutex: modules whose host state is shared by every
    // guest thread set it around their registration. Such calls must never block on the guest.
    std::mutex* serialize = nullptr;

private:
    struct Entry {
        std::string name;
        GuestFn fn = nullptr;  // nullptr (and no `named`) = unimplemented: log once, return 0
        std::mutex* lock = nullptr;
        NamedFn named = nullptr;
        bool warned = false;
    };
    static std::size_t index(GuestAddr thunk) { return (thunk - kThunkBase) / kThunkStride; }

    std::vector<std::pair<std::string, NamedFn>> prefixes_;
    std::vector<Entry> entries_;
    std::unordered_map<std::string, std::size_t> by_name_;
};

// Service registration (one function per module, called once at startup).
void register_nn_os(HleTable&);
void register_nn_mem(HleTable&);
void register_nn_err(HleTable&);
void register_libc(HleTable&);
void register_printf(HleTable&);
void register_nn_ldn(HleTable&);
void register_nn_time(HleTable&);
void register_nn_oe(HleTable&);
void register_nn_diag(HleTable&);
void register_nn_fs(HleTable&, const std::string& romfs_dir);
void register_nn_hid(HleTable&);
void register_nn_neutral(HleTable&);
void register_nn_audio(HleTable&);
void register_nn_util(HleTable&);
void register_nn_swkbd(HleTable&);
void register_nn_account(HleTable&);
void register_nn_nifm(HleTable&);
void register_nn_os_sync(HleTable&);
void register_nn_os_thread(HleTable&);

}  // namespace armsvr

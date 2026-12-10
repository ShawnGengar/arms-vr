// nn::account: a single local user ("Player"), always selected, never linked to a Nintendo account or the
// network service. UserHandle = {Uid (2 x u64), void* context}; the shim keeps nothing: the handle carries the uid.
#include "runtime/hle.h"
#include "runtime/nn_os_sync.h"

namespace armsvr {
namespace {

constexpr std::uint64_t kUid[2] = {0x41524d535652ull, 1};  // "ARMSVR", arbitrary but non-zero (zero = invalid uid)
// shortcut: description 3 is a guess for "service not available"; refine if the game branches on the code.
constexpr std::uint64_t kResultUnavailable = 124 | (3 << 9);  // nn::Result(module 124 = account)

void write_uid(GuestMemory& m, GuestAddr out) {
    if (!m.contains(out, 16)) return;
    m.write<std::uint64_t>(out, kUid[0]);
    m.write<std::uint64_t>(out + 8, kUid[1]);
}
void nop(GuestContext&, GuestMemory&) {}
void unavailable(GuestContext& c, GuestMemory&) { c.x[0] = kResultUnavailable; }

void list_all_users(GuestContext& c, GuestMemory& m) {  // (int* out_count, Uid* users, int capacity)
    if (m.contains(c.x[0], 4)) m.write<std::int32_t>(c.x[0], 1);
    if (static_cast<std::int32_t>(c.x[2]) >= 1) write_uid(m, c.x[1]);
    c.x[0] = 0;
}
void user_exists(GuestContext& c, GuestMemory& m) {  // (bool* out, const Uid&)
    if (m.contains(c.x[0], 1)) m.write<std::uint8_t>(c.x[0], 1);
    c.x[0] = 0;
}
void write_handle(GuestContext& c, GuestMemory& m) {  // OpenPreselectedUser(UserHandle*) / OpenUser(UserHandle*, const Uid&)
    if (m.contains(c.x[0], 24)) {
        write_uid(m, c.x[0]);
        m.write<std::uint64_t>(c.x[0] + 16, 1);
    }
    c.x[0] = 0;
}
void get_user_id(GuestContext& c, GuestMemory& m) {  // (Uid* out, const UserHandle&)
    write_uid(m, c.x[0]);
    c.x[0] = 0;
}
void get_nickname(GuestContext& c, GuestMemory& m) {  // (Nickname* out (char[0x21]), const Uid&)
    if (m.contains(c.x[0], 0x21)) {
        std::memset(m.host(c.x[0]), 0, 0x21);
        std::memcpy(m.host(c.x[0]), "Player", 7);
    }
    c.x[0] = 0;
}
void load_profile_image(GuestContext& c, GuestMemory& m) {  // (size_t* out_size, void*, size_t, const Uid&): no image
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], 0);
    c.x[0] = 0;
}
void show_user_selector(GuestContext& c, GuestMemory& m) {  // (Uid* out, const UserSelectionSettings&)
    write_uid(m, c.x[0]);
    c.x[0] = 0;
}
void network_account_available(GuestContext& c, GuestMemory& m) {  // (bool* out, const UserHandle&)
    if (m.contains(c.x[0], 1)) m.write<std::uint8_t>(c.x[0], 0);
    c.x[0] = 0;
}
void has_done(GuestContext& c, GuestMemory& m) {  // AsyncContext::HasDone(bool*): requests fail at once
    if (m.contains(c.x[1], 1)) m.write<std::uint8_t>(c.x[1], 1);
    c.x[0] = 0;
}
void async_get_system_event(GuestContext& c, GuestMemory&) {  // Result (AsyncContext*, nn::os::SystemEvent*)
    register_signaled_system_event(c.x[1]);
    c.x[0] = 0;
}

}  // namespace

void register_nn_account(HleTable& t) {
    t.add("_ZN2nn7account10InitializeEv", nop);
    t.add("_ZN2nn7account12ListAllUsersEPiPNS0_3UidEi", list_all_users);
    t.add("_ZN2nn7account16GetUserExistenceEPbRKNS0_3UidE", user_exists);
    t.add("_ZN2nn7account19OpenPreselectedUserEPNS0_10UserHandleE", write_handle);
    t.add("_ZN2nn7account8OpenUserEPNS0_10UserHandleERKNS0_3UidE", write_handle);
    t.add("_ZN2nn7account9CloseUserERKNS0_10UserHandleE", nop);
    t.add("_ZN2nn7account9GetUserIdEPNS0_3UidERKNS0_10UserHandleE", get_user_id);
    t.add("_ZN2nn7account11GetNicknameEPNS0_8NicknameERKNS0_3UidE", get_nickname);
    t.add("_ZN2nn7account16LoadProfileImageEPmPvmRKNS0_3UidE", load_profile_image);
    t.add("_ZN2nn7account16ShowUserSelectorEPNS0_3UidERKNS0_21UserSelectionSettingsE", show_user_selector);
    t.add("_ZN2nn7account32IsNetworkServiceAccountAvailableEPbRKNS0_10UserHandleE", network_account_available);
    t.add("_ZN2nn7account36EnsureNetworkServiceAccountAvailableERKNS0_10UserHandleE", unavailable);
    t.add("_ZN2nn7account26GetNetworkServiceAccountIdEPNS0_23NetworkServiceAccountIdERKNS0_10UserHandleE", unavailable);
    t.add("_ZN2nn7account29LoadCachedNintendoAccountInfoEPNS0_25CachedNintendoAccountInfoERKNS0_10UserHandleEPvm", unavailable);
    t.add("_ZN2nn7account37LoadNetworkServiceAccountIdTokenCacheEPmPcmRKNS0_10UserHandleE", unavailable);
    t.add("_ZN2nn7account44EnsureNetworkServiceAccountIdTokenCacheAsyncEPNS0_12AsyncContextERKNS0_10UserHandleE", unavailable);
    t.add("_ZN2nn7account25CachedNintendoAccountInfoC1Ev", nop);
    t.add("_ZN2nn7account12AsyncContextC1Ev", nop);
    t.add("_ZN2nn7account12AsyncContextD1Ev", nop);
    t.add("_ZN2nn7account12AsyncContext6CancelEv", nop);
    t.add("_ZN2nn7account12AsyncContext7HasDoneEPb", has_done);
    t.add("_ZN2nn7account12AsyncContext9GetResultEv", unavailable);
    t.add("_ZN2nn7account12AsyncContext14GetSystemEventEPNS_2os11SystemEventE", async_get_system_event);
}

}  // namespace armsvr

// nn::nifm (network interface): the PC port plays offline, so the network is never available and every
// request fails. Online features (ranked matches, Party Crash) stay unreachable, as on a console with no Wi-Fi.
#include "runtime/hle.h"

namespace armsvr {
namespace {

// shortcut: description 1 is a guess for "not connected"; replace with the real code if the game branches on it.
constexpr std::uint64_t kResultNotConnected = (1 << 9) | 110;  // nn::Result(module 110 = nifm, description 1)

void ok(GuestContext& c, GuestMemory&) { c.x[0] = 0; }
void nop(GuestContext&, GuestMemory&) {}
void ret_false(GuestContext& c, GuestMemory&) { c.x[0] = 0; }
void not_connected(GuestContext& c, GuestMemory&) { c.x[0] = kResultNotConnected; }

}  // namespace

void register_nn_nifm(HleTable& t) {
    t.add("_ZN2nn4nifm10InitializeEv", ok);
    t.add("_ZN2nn4nifm18IsNetworkAvailableEv", ret_false);
    t.add("_ZN2nn4nifm19SetLocalNetworkModeEb", nop);
    t.add("_ZN2nn4nifm27SubmitNetworkRequestAndWaitEv", nop);
    t.add("_ZN2nn4nifm26HandleNetworkRequestResultEv", not_connected);
    t.add("_ZN2nn4nifm22GetCurrentIpConfigInfoEP7in_addrS2_S2_S2_S2_", not_connected);
    t.add("_ZN2nn4nifm22GetCurrentProxySettingEPNS0_12ProxySettingE", not_connected);
    t.add("_ZN2nn4nifm26GetCurrentPrimaryIpAddressEP7in_addr", not_connected);
}

}  // namespace armsvr

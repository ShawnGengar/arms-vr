// nn::ldn (local wireless play). ARMS builds Ipv4Address values with it during start-up; there is no
// local network on the PC port, so only the pure helper is real and everything else stays unimplemented.
#include "runtime/hle.h"

namespace armsvr {
namespace {

// Ipv4Address MakeIpv4Address(uint8_t a, b, c, d): one 32-bit value in w0, a being the most significant byte.
void make_ipv4(GuestContext& c, GuestMemory&) {
    c.x[0] = (static_cast<std::uint32_t>(c.x[0] & 0xFF) << 24) | (static_cast<std::uint32_t>(c.x[1] & 0xFF) << 16) |
             (static_cast<std::uint32_t>(c.x[2] & 0xFF) << 8) | static_cast<std::uint32_t>(c.x[3] & 0xFF);
}

}  // namespace

void register_nn_ldn(HleTable& t) { t.add("_ZN2nn3ldn15MakeIpv4AddressEhhhh", make_ipv4); }

}  // namespace armsvr

// Services the PC port does not provide (network, local wireless, friends, play reports, TLS, web applet, the
// shop, in-game movie player): every import answers 0 (Result success / false / null), and each distinct one is
// logged once so a function the game really depends on shows up. Real implementations go in their own module.
#include <mutex>
#include <unordered_set>

#include "runtime/hle.h"

namespace armsvr {
namespace {

void neutral_call(GuestContext& c, GuestMemory&, const std::string& name) {
    static std::mutex lock;
    static std::unordered_set<std::string> seen;
    {
        std::lock_guard<std::mutex> g(lock);
        if (seen.insert(name).second) log("neutral stub: %s", name.c_str());
    }
    c.x[0] = 0;
}

}  // namespace

void register_nn_neutral(HleTable& t) {
    for (const char* p : {"_ZN2nn6socket", "_ZN2nn3ldn", "_ZNK2nn3ldn", "_ZN2nn7friends", "_ZNK2nn7friends", "_ZN2nn5prepo",
                          "_ZN2nn3ssl", "_ZN2nn3nsd", "_ZN2nn2ec", "_ZN2nn3web", "_ZN5movie"})
        t.add_prefix(p, neutral_call);
}

}  // namespace armsvr

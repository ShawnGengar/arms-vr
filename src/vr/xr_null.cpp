#include "vr/xr_runtime.h"

namespace armsvr {
namespace {

class NullXr final : public XrRuntime {
public:
    const char* name() const override { return "none (flat)"; }
    bool poll(XrFrame& out) override {
        out = {};
        return false;
    }
};

}  // namespace

std::unique_ptr<XrRuntime> create_null_xr() { return std::make_unique<NullXr>(); }

}  // namespace armsvr

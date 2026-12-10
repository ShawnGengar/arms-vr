#include "runtime/hle.h"

namespace armsvr {

GuestAddr HleTable::add(const std::string& name, GuestFn fn) {
    if (auto it = by_name_.find(name); it != by_name_.end()) {
        Entry& e = entries_[it->second];
        e.fn = fn, e.named = nullptr, e.lock = fn ? serialize : nullptr;
        return kThunkBase + it->second * kThunkStride;
    }
    by_name_.emplace(name, entries_.size());
    entries_.push_back({name, fn, fn ? serialize : nullptr, nullptr});
    return kThunkBase + (entries_.size() - 1) * kThunkStride;
}

GuestAddr HleTable::add_named(const std::string& name, NamedFn fn) {
    const GuestAddr a = add(name, nullptr);
    Entry& e = entries_[index(a)];
    e.named = fn, e.lock = serialize;
    return a;
}

GuestAddr HleTable::resolve(const std::string& name) {
    GuestAddr a = find(name);
    if (a) return a;
    for (const auto& [prefix, fn] : prefixes_)
        if (name.rfind(prefix, 0) == 0) return add_named(name, fn);
    return add(name, nullptr);
}

GuestAddr HleTable::find(const std::string& name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? 0 : kThunkBase + it->second * kThunkStride;
}

void HleTable::call(GuestAddr thunk, GuestContext& ctx, GuestMemory& mem) {
    Entry& e = entries_[index(thunk)];
    if (!trace_prefix.empty() && (trace_prefix == "*" || e.name.compare(0, trace_prefix.size(), trace_prefix) == 0))
        log("call %s(0x%llx, 0x%llx, 0x%llx, 0x%llx)%s from 0x%llx", e.name.c_str(), static_cast<unsigned long long>(ctx.x[0]),
            static_cast<unsigned long long>(ctx.x[1]), static_cast<unsigned long long>(ctx.x[2]),
            static_cast<unsigned long long>(ctx.x[3]), e.fn || e.named ? "" : " [unimplemented]", static_cast<unsigned long long>(ctx.x[30]));
    if (e.fn || e.named) {
        std::unique_lock<std::mutex> g;
        if (e.lock) g = std::unique_lock<std::mutex>(*e.lock);
        return e.fn ? e.fn(ctx, mem) : e.named(ctx, mem, e.name);
    }
    if (stop_on_unimplemented) throw GuestStop{"unimplemented HLE import: " + e.name, ctx.x[30]};
    if (!e.warned) {
        log("unimplemented HLE: %s (returning 0)", e.name.c_str());
        e.warned = true;
    }
    ctx.x[0] = 0;
}

}  // namespace armsvr

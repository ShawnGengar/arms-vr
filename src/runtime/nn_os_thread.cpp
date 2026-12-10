// nn::os threads on real host threads. Each guest thread gets its own std::thread and GuestContext:
// SP at the top of the stack the game hands to CreateThread, the argument in X0, its own TLS block
// (TPIDRRO_EL0, a zeroed page at kGuestThreadTls + id * 0x1000) and its own TLS slot values (nn_os.cpp).
// ThreadType objects are never written: the host keeps the state, keyed by their guest address.
// The main thread is the host thread that runs main(); it uses the fixed layout in guest_layout.h.
#include <atomic>
#include <bit>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#include <unordered_map>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "runtime/dispatch.h"
#include "runtime/guest_layout.h"
#include "runtime/hle.h"
#include "runtime/nn_os_sync.h"

namespace armsvr {
namespace {

constexpr std::uint64_t kTickHz = 19'200'000;
constexpr std::int32_t kDefaultPriority = 16;  // nn::os::DefaultThreadPriority

struct Thread {
    GuestAddr obj = 0, entry = 0, arg = 0, stack = 0, tls = 0;
    std::uint64_t stack_size = 0, id = 0;
    std::int32_t priority = kDefaultPriority;
    std::atomic<std::int32_t> core{0};
    std::string name;
    std::thread host;
    std::once_flag joined;
    std::atomic<bool> done{false};  // the guest function returned: the ThreadType's memory may be reused without DestroyThread
};
std::mutex g_threads_lock;  // g_threads and the mutable fields (priority, name)
std::unordered_map<GuestAddr, std::unique_ptr<Thread>> g_threads;
std::uint64_t g_next_id = 2;
Thread g_main;  // fields set in register_nn_os_thread
std::mutex g_live_lock;
std::vector<std::tuple<std::string, GuestContext*, std::thread::id>> g_live;  // diagnostics: contexts of the running guest threads
void live_add(const std::string& name, GuestContext* c) {
    std::lock_guard<std::mutex> g(g_live_lock);
    g_live.emplace_back(name, c, std::this_thread::get_id());
}
void live_remove(GuestContext* c) {
    std::lock_guard<std::mutex> g(g_live_lock);
    std::erase_if(g_live, [c](const auto& e) { return std::get<1>(e) == c; });
}
thread_local Thread* t_self = nullptr;  // nullptr: the main thread
thread_local GuestContext* t_ctx = nullptr;

Thread& self() { return t_self ? *t_self : g_main; }
Thread* find(GuestAddr obj) {  // caller holds g_threads_lock
    if (obj == kGuestMainThread) return &g_main;
    auto it = g_threads.find(obj);
    return it == g_threads.end() ? nullptr : it->second.get();
}
Thread& known(GuestContext& c, GuestAddr obj, const char* what) {
    Thread* t = find(obj);
    if (!t) throw GuestStop{std::string("nn::os::") + what + " on a ThreadType that CreateThread never saw", c.x[30]};
    return *t;
}

void run_thread(Thread& t) {
    t_self = &t;
    GuestContext ctx;
    ctx.sp = (t.stack + t.stack_size) & ~GuestAddr{15};
    ctx.tpidrro_el0 = t.tls;
    ctx.x[0] = t.arg;
    ctx.x[30] = 0;
    ctx.pc = t.entry;
    t_ctx = &ctx;
    live_add(t.name, &ctx);
    try {
        Dispatcher::active()->call(t.entry, ctx);
    } catch (const GuestStop& s) {  // one guest thread stopping stops the game, as on the main thread
        log("guest stopped in thread %llu '%s': %s", static_cast<unsigned long long>(t.id), t.name.c_str(), s.reason.c_str());
        log("  pc 0x%llx, lr 0x%llx, sp 0x%llx", static_cast<unsigned long long>(s.pc ? s.pc : ctx.pc),
            static_cast<unsigned long long>(ctx.x[30]), static_cast<unsigned long long>(ctx.sp));
        {  // return-address candidates on the stack: a poor man's backtrace (the game has no unwind info at run time)
            GuestMemory& mem = Dispatcher::active()->memory();
            std::string frames;
            int found = 0;
            const GuestAddr start = ctx.sp & ~GuestAddr{7};
            const GuestAddr stack_top = (t.stack + t.stack_size) & ~GuestAddr{7};
            GuestAddr end = start + 0x2000;
            if (start >= t.stack && start < stack_top && end > stack_top) end = stack_top;
            for (GuestAddr a = start; a < end && found < 24 && mem.is_readable(a, 8); a += 8) {
                const std::uint64_t v = mem.read<std::uint64_t>(a);
                if (v >= 0x0800'0000 && v < 0x0976'9000 && (v & 3) == 0) {
                    char b[24];
                    std::snprintf(b, sizeof b, " 0x%llx", static_cast<unsigned long long>(v));
                    frames += b, ++found;
                }
            }
            log("  stack scan:%s", frames.c_str());
        }
        run_exit_hook("guest stopped");
        std::fflush(nullptr);
        const UINT exit_code = (s.reason == "window closed by the user") ? 0u : 2u;
        // TerminateProcess skips unsafe DllMain(DLL_PROCESS_DETACH) in loaded GPU/OpenXR DLLs while
        // other guest std::threads are still running (preventing 0xffffffffffffffff shutdown faults).
        TerminateProcess(GetCurrentProcess(), exit_code);
    }
    live_remove(&ctx);
    t_ctx = nullptr;
    t.done = true;
    guest_thread_leave();
}

// The game reads ThreadType::_stack (+0x50) inline (its "is this pointer on a thread stack?" test decides whether a
// string is copied or kept by pointer), so the host-side thread state is mirrored into those fields; +0x58 is the size.
void publish_stack(GuestMemory& m, GuestAddr obj, GuestAddr stack, std::uint64_t size) {
    if (!m.contains(obj, 0x60)) return;
    m.write<std::uint64_t>(obj + 0x50, stack);
    m.write<std::uint64_t>(obj + 0x58, size);
}
// Result CreateThread(ThreadType*, void (*fn)(void*), void* arg, void* stack, size_t stack_size, int priority[, int core])
void create_thread_impl(GuestContext& c, GuestMemory& m, bool has_core) {
    const GuestAddr obj = c.x[0], stack = c.x[3];
    const std::uint64_t size = c.x[4];
    if (!m.contains(stack, size) || size < 0x1000) throw GuestStop{"nn::os::CreateThread with a stack outside guest memory", c.x[30]};
    std::lock_guard<std::mutex> g(g_threads_lock);
    if (Thread* old = find(obj); old && old->host.joinable()) {
        // The game freed or reused the ThreadType memory without DestroyThread: fine once that thread has returned.
        if (!old->done)
            throw GuestStop{"nn::os::CreateThread on 0x" + std::to_string(obj) + ", a ThreadType whose thread '" + old->name + "' is still running",
                            c.x[30]};
        old->host.join();
        g_threads.erase(obj);
    }
    if (g_next_id >= kGuestMaxThreads) throw GuestStop{"nn::os::CreateThread: too many threads for the TLS area", c.x[30]};
    auto t = std::make_unique<Thread>();
    t->obj = obj, t->entry = c.x[1], t->arg = c.x[2], t->stack = stack, t->stack_size = size;
    t->priority = static_cast<std::int32_t>(c.x[5]);
    std::int32_t core = self().core.load(std::memory_order_relaxed);
    if (has_core) {
        const std::int32_t req = static_cast<std::int32_t>(c.x[6]);
        if (req >= 0 && req <= 2) core = req;
    }
    t->core.store(core, std::memory_order_relaxed);
    t->id = g_next_id++;
    t->tls = kGuestThreadTls + t->id * 0x1000;
    t->name = "thread" + std::to_string(t->id);
    if (!m.commit(t->tls, 0x1000)) throw GuestStop{"nn::os::CreateThread: cannot commit the TLS block", c.x[30]};
    publish_stack(m, obj, stack, size);
    g_threads[obj] = std::move(t);
    c.x[0] = 0;
}
void create_thread_6(GuestContext& c, GuestMemory& m) { create_thread_impl(c, m, false); }
void create_thread_7(GuestContext& c, GuestMemory& m) { create_thread_impl(c, m, true); }
void start_thread(GuestContext& c, GuestMemory&) {
    std::lock_guard<std::mutex> g(g_threads_lock);
    Thread& t = known(c, c.x[0], "StartThread");
    if (t.host.joinable()) return;
    guest_thread_enter();  // counted before it runs, so the creator's next wait is not taken for a deadlock
    t.host = std::thread(run_thread, std::ref(t));
}
void join(Thread& t) {
    if (&t == &self()) throw GuestStop{"nn::os::WaitThread on the calling thread", 0};
    std::call_once(t.joined, [&] { if (t.host.joinable()) t.host.join(); });
}
void wait_thread(GuestContext& c, GuestMemory&) {
    Thread* t;
    {
        std::lock_guard<std::mutex> g(g_threads_lock);
        t = &known(c, c.x[0], "WaitThread");
    }
    join(*t);  // outside the lock: the thread may create or name threads before it exits
}
void destroy_thread(GuestContext& c, GuestMemory& m) {
    wait_thread(c, m);
    std::lock_guard<std::mutex> g(g_threads_lock);
    if (c.x[0] != kGuestMainThread) g_threads.erase(c.x[0]);
}

void get_current_thread(GuestContext& c, GuestMemory& m) {
    const Thread& t = self();
    if (t.obj == kGuestMainThread) publish_stack(m, t.obj, t.stack, t.stack_size);
    c.x[0] = t.obj;
}
void get_thread_id(GuestContext& c, GuestMemory&) {
    std::lock_guard<std::mutex> g(g_threads_lock);
    c.x[0] = known(c, c.x[0], "GetThreadId").id;
}
void get_thread_priority(GuestContext& c, GuestMemory&) {
    std::lock_guard<std::mutex> g(g_threads_lock);
    c.x[0] = static_cast<std::uint32_t>(known(c, c.x[0], "GetThreadPriority").priority);
}
void change_thread_priority(GuestContext& c, GuestMemory&) {  // int ChangeThreadPriority(ThreadType*, int): returns the old one
    std::lock_guard<std::mutex> g(g_threads_lock);
    Thread& t = known(c, c.x[0], "ChangeThreadPriority");
    const std::int32_t old = t.priority;
    t.priority = static_cast<std::int32_t>(c.x[1]);  // host scheduling ignores it
    c.x[0] = static_cast<std::uint32_t>(old);
}
void set_thread_name(GuestContext& c, GuestMemory& m) {  // (ThreadType*, const char*): for logs
    const std::string name = m.contains(c.x[1], 1) ? m.read_cstr(c.x[1], 64) : "";
    std::lock_guard<std::mutex> g(g_threads_lock);
    if (Thread* t = find(c.x[0])) t->name = name;
}
void set_thread_core_mask(GuestContext& c, GuestMemory&) {  // (ThreadType*, int idealCore, uint64_t affinityMask)
    std::lock_guard<std::mutex> g(g_threads_lock);
    Thread* t = find(c.x[0]);
    if (!t) return;
    const std::int32_t ideal = static_cast<std::int32_t>(c.x[1]);
    const std::uint64_t mask = c.x[2] & 0b111ull;
    if (ideal >= 0 && ideal <= 2) t->core.store(ideal, std::memory_order_relaxed);
    else if (mask) t->core.store(static_cast<std::int32_t>(std::countr_zero(mask)), std::memory_order_relaxed);
}
void yield_thread(GuestContext&, GuestMemory&) { std::this_thread::yield(); }
void nop(GuestContext&, GuestMemory&) {}

void current_core(GuestContext& c, GuestMemory&) {
    c.x[0] = static_cast<std::uint32_t>(self().core.load(std::memory_order_relaxed));
}
void available_core_mask(GuestContext& c, GuestMemory&) { c.x[0] = 0b111; }  // cores 0-2 are usable by applications
void get_current_stack_info(GuestContext& c, GuestMemory& m) {  // (uintptr_t* out_bottom, size_t* out_size)
    const Thread& t = self();
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], t.stack);
    if (m.contains(c.x[1], 8)) m.write<std::uint64_t>(c.x[1], t.stack_size);
}
void generate_random_bytes(GuestContext& c, GuestMemory& m) {  // (void*, size_t)
    if (!m.contains(c.x[0], c.x[1])) return;
    thread_local std::mt19937_64 rng{std::random_device{}()};
    for (std::uint64_t i = 0; i < c.x[1]; ++i) m.host(c.x[0])[i] = static_cast<std::uint8_t>(rng());
}
void convert_to_tick(GuestContext& c, GuestMemory&) {  // TimeSpan (ns) -> Tick
    c.x[0] = static_cast<std::uint64_t>(static_cast<__int128>(static_cast<std::int64_t>(c.x[0])) * kTickHz / 1'000'000'000);
}
void convert_to_time_span(GuestContext& c, GuestMemory&) {  // Tick -> TimeSpan (ns)
    c.x[0] = static_cast<std::uint64_t>(static_cast<__int128>(static_cast<std::int64_t>(c.x[0])) * 1'000'000'000 / kTickHz);
}

}  // namespace

namespace { void (*g_exit_hook)(const char*) = nullptr; }
void set_exit_hook(void (*hook)(const char*)) { g_exit_hook = hook; }
void run_exit_hook(const char* why) { if (g_exit_hook) g_exit_hook(why); }
GuestContext* current_guest_context() { return t_ctx; }
void set_current_guest_context(GuestContext* c) {
    t_ctx = c;
    if (c) live_add("main", c);
}
void dump_guest_threads() {
    std::lock_guard<std::mutex> g(g_live_lock);
    for (const auto& [name, c, id] : g_live)
        log("  thread '%s': pc 0x%llx lr 0x%llx sp 0x%llx: %s", name.c_str(), static_cast<unsigned long long>(c->pc),
            static_cast<unsigned long long>(c->x[30]), static_cast<unsigned long long>(c->sp), describe_wait(id).c_str());
}

void register_nn_os_thread(HleTable& t) {
    g_main.obj = kGuestMainThread, g_main.tls = kGuestTls, g_main.id = 1, g_main.name = "main";
    g_main.stack = kGuestStackTop - kGuestStackSize, g_main.stack_size = kGuestStackSize;
    t.add("_ZN2nn2os12CreateThreadEPNS0_10ThreadTypeEPFvPvES3_S3_mi", create_thread_6);
    t.add("_ZN2nn2os12CreateThreadEPNS0_10ThreadTypeEPFvPvES3_S3_mii", create_thread_7);
    t.add("_ZN2nn2os11StartThreadEPNS0_10ThreadTypeE", start_thread);
    t.add("_ZN2nn2os10WaitThreadEPNS0_10ThreadTypeE", wait_thread);
    t.add("_ZN2nn2os13DestroyThreadEPNS0_10ThreadTypeE", destroy_thread);
    t.add("_ZN2nn2os16GetCurrentThreadEv", get_current_thread);
    t.add("_ZN2nn2os11GetThreadIdEPKNS0_10ThreadTypeE", get_thread_id);
    t.add("_ZN2nn2os17GetThreadPriorityEPKNS0_10ThreadTypeE", get_thread_priority);
    t.add("_ZN2nn2os20ChangeThreadPriorityEPNS0_10ThreadTypeEi", change_thread_priority);
    for (const char* n : {"_ZN2nn2os13SetThreadNameEPNS0_10ThreadTypeEPKc", "_ZN2nn2os20SetThreadNamePointerEPNS0_10ThreadTypeEPKc"})
        t.add(n, set_thread_name);
    t.add("_ZN2nn2os17SetThreadCoreMaskEPNS0_10ThreadTypeEim", set_thread_core_mask);
    t.add("_ZN2nn2os11YieldThreadEv", yield_thread);
    t.add("_ZN2nn2os20GetCurrentCoreNumberEv", current_core);
    t.add("_ZN2nn2os26GetThreadAvailableCoreMaskEv", available_core_mask);
    t.add("_ZN2nn2os19GetCurrentStackInfoEPmS1_", get_current_stack_info);
    t.add("_ZN2nn2os19GenerateRandomBytesEPvm", generate_random_bytes);
    t.add("_ZN2nn2os13ConvertToTickENS_8TimeSpanE", convert_to_tick);
    t.add("_ZN2nn2os17ConvertToTimeSpanENS0_4TickE", convert_to_time_span);
    for (const char* n : {"_ZN2nn2os14FlushDataCacheEPKvm",
                          "_ZN2nn2os23SetUserExceptionHandlerEPFvPNS0_17UserExceptionInfoEEPvmS2_"})
        t.add(n, nop);
}

}  // namespace armsvr

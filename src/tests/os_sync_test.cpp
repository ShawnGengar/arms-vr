// nn::os threads and synchronisation on real host threads, driven through the HLE thunks as the game does.
#include <atomic>
#include <chrono>
#include <thread>

#include "runtime/dispatch.h"
#include "runtime/guest_layout.h"
#include "runtime/host_settings.h"
#include "runtime/nn_os_sync.h"
#include "tests/check.h"

using namespace armsvr;

namespace {

GuestMemory* g_mem;
HleTable* g_hle;
Dispatcher* g_dispatcher;

std::uint64_t call(const char* name, std::uint64_t a = 0, std::uint64_t b = 0, std::uint64_t c = 0, std::uint64_t d = 0,
                   std::uint64_t e = 0, std::uint64_t f = 0, std::uint64_t g = 0) {
    GuestContext ctx;
    ctx.x[0] = a, ctx.x[1] = b, ctx.x[2] = c, ctx.x[3] = d, ctx.x[4] = e, ctx.x[5] = f, ctx.x[6] = g;
    const GuestAddr thunk = g_hle->find(name);
    CHECK(thunk != 0);
    g_dispatcher->call(thunk, ctx);
    return ctx.x[0];
}
// A host thread that counts as a guest thread (for deadlock detection), like the ones CreateThread starts.
template <class F> std::thread guest_thread(F f) {
    guest_thread_enter();
    return std::thread([f] { f(); guest_thread_leave(); });
}

constexpr GuestAddr kMutex = 0x1000, kCv = 0x1100, kEvent = 0x1200, kSema = 0x1300, kQueue = 0x1400, kThread = 0x1500;
constexpr const char* kLock = "_ZN2nn2os9LockMutexEPNS0_9MutexTypeE";
constexpr const char* kUnlock = "_ZN2nn2os11UnlockMutexEPNS0_9MutexTypeE";

void mutex_excludes_and_recurses() {
    call("_ZN2nn2os15InitializeMutexEPNS0_9MutexTypeEbi", kMutex, 1, 0);
    std::uint64_t counter = 0;  // deliberately not atomic: only the guest mutex protects it
    auto work = [&] {
        for (int i = 0; i < 20000; ++i) {
            call(kLock, kMutex);
            call(kLock, kMutex);  // recursive
            ++counter;
            call(kUnlock, kMutex);
            call(kUnlock, kMutex);
        }
    };
    std::thread a = guest_thread(work), b = guest_thread(work);
    a.join(), b.join();
    CHECK(counter == 40000);
    call(kLock, kMutex);
    std::thread other = guest_thread([] { CHECK(call("_ZN2nn2os12TryLockMutexEPNS0_9MutexTypeE", kMutex) == 0); });
    other.join();
    call(kUnlock, kMutex);
}

void event_wakes_waiter_and_auto_clears() {
    call("_ZN2nn2os15InitializeEventEPNS0_9EventTypeEbNS0_14EventClearModeE", kEvent, 0, 1);  // AutoClear
    std::atomic<bool> woke{false};
    std::thread w = guest_thread([&] { call("_ZN2nn2os9WaitEventEPNS0_9EventTypeE", kEvent); woke = true; });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(!woke);
    call("_ZN2nn2os11SignalEventEPNS0_9EventTypeE", kEvent);
    w.join();
    CHECK(woke);
    CHECK(call("_ZN2nn2os12TryWaitEventEPNS0_9EventTypeE", kEvent) == 0);  // consumed by the waiter
    CHECK(call("_ZN2nn2os14TimedWaitEventEPNS0_9EventTypeENS_8TimeSpanE", kEvent, 5'000'000) == 0);  // times out
}

void semaphore_and_queue_block_until_released() {
    call("_ZN2nn2os19InitializeSemaphoreEPNS0_13SemaphoreTypeEii", kSema, 0, 4);
    call("_ZN2nn2os22InitializeMessageQueueEPNS0_16MessageQueueTypeEPmm", kQueue, 0, 1);
    std::thread consumer = guest_thread([] {
        call("_ZN2nn2os16AcquireSemaphoreEPNS0_13SemaphoreTypeE", kSema);
        call("_ZN2nn2os19ReceiveMessageQueueEPmPNS0_16MessageQueueTypeE", 0x2000, kQueue);
        call("_ZN2nn2os19ReceiveMessageQueueEPmPNS0_16MessageQueueTypeE", 0x2008, kQueue);
    });
    call("_ZN2nn2os16ReleaseSemaphoreEPNS0_13SemaphoreTypeE", kSema);
    call("_ZN2nn2os16SendMessageQueueEPNS0_16MessageQueueTypeEm", kQueue, 11);
    call("_ZN2nn2os16SendMessageQueueEPNS0_16MessageQueueTypeEm", kQueue, 22);  // capacity 1: waits for the consumer
    consumer.join();
    CHECK(g_mem->read<std::uint64_t>(0x2000) == 11 && g_mem->read<std::uint64_t>(0x2008) == 22);
}

void condition_variable_hands_over() {
    call("_ZN2nn2os27InitializeConditionVariableEPNS0_21ConditionVariableTypeE", kCv);
    bool ready = false;  // protected by the guest mutex
    std::thread w = guest_thread([&] {
        call(kLock, kMutex);
        while (!ready) call("_ZN2nn2os21WaitConditionVariableEPNS0_21ConditionVariableTypeEPNS0_9MutexTypeE", kCv, kMutex);
        call(kUnlock, kMutex);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    call(kLock, kMutex);
    ready = true;
    call("_ZN2nn2os23SignalConditionVariableEPNS0_21ConditionVariableTypeE", kCv);
    call(kUnlock, kMutex);
    w.join();
    CHECK(ready);
}

// CreateThread/StartThread/WaitThread with an HLE function as the entry point: it runs on another host
// thread, gets its argument in X0 and a stack inside the one passed in.
std::atomic<std::uint64_t> g_seen_arg{0}, g_seen_sp{0}, g_seen_core{99};
std::thread::id g_seen_thread;
void thread_body(GuestContext& c, GuestMemory&) {
    g_seen_arg = c.x[0], g_seen_sp = c.sp;
    g_seen_thread = std::this_thread::get_id();
    g_seen_core = call("_ZN2nn2os20GetCurrentCoreNumberEv");
}
void create_start_wait() {
    const GuestAddr body = g_hle->add("test_thread_body", thread_body);
    constexpr GuestAddr kStack = 0x10000, kStackSize = 0x4000;
    CHECK(call("_ZN2nn2os12CreateThreadEPNS0_10ThreadTypeEPFvPvES3_S3_mi", kThread, body, 0x1234, kStack, kStackSize, 16) == 0);
    call("_ZN2nn2os11StartThreadEPNS0_10ThreadTypeE", kThread);
    call("_ZN2nn2os10WaitThreadEPNS0_10ThreadTypeE", kThread);
    CHECK(g_seen_arg == 0x1234);
    CHECK(g_seen_sp == kStack + kStackSize);
    CHECK(g_seen_thread != std::this_thread::get_id());
    CHECK(g_seen_core == 0);
    call("_ZN2nn2os13DestroyThreadEPNS0_10ThreadTypeE", kThread);

    CHECK(call("_ZN2nn2os12CreateThreadEPNS0_10ThreadTypeEPFvPvES3_S3_mii", kThread, body, 0x5678, kStack, kStackSize, 16, 2) == 0);
    call("_ZN2nn2os11StartThreadEPNS0_10ThreadTypeE", kThread);
    call("_ZN2nn2os10WaitThreadEPNS0_10ThreadTypeE", kThread);
    CHECK(g_seen_core == 2);
    call("_ZN2nn2os13DestroyThreadEPNS0_10ThreadTypeE", kThread);

    CHECK(call("_ZN2nn2os12CreateThreadEPNS0_10ThreadTypeEPFvPvES3_S3_mi", kThread, body, 0x9999, kStack, kStackSize, 16) == 0);
    call("_ZN2nn2os17SetThreadCoreMaskEPNS0_10ThreadTypeEim", kThread, 1, 0b010);
    call("_ZN2nn2os11StartThreadEPNS0_10ThreadTypeE", kThread);
    call("_ZN2nn2os10WaitThreadEPNS0_10ThreadTypeE", kThread);
    CHECK(g_seen_core == 1);
    call("_ZN2nn2os13DestroyThreadEPNS0_10ThreadTypeE", kThread);

    call("_ZN2nn2os17SetThreadCoreMaskEPNS0_10ThreadTypeEim", kGuestMainThread, static_cast<std::uint64_t>(-1), 0b100);
    CHECK(call("_ZN2nn2os20GetCurrentCoreNumberEv") == 2);
    call("_ZN2nn2os17SetThreadCoreMaskEPNS0_10ThreadTypeEim", kGuestMainThread, 0, 0b001);
    CHECK(call("_ZN2nn2os20GetCurrentCoreNumberEv") == 0);
}

void c_abi_events_and_system_events() {
    constexpr GuestAddr kCEv = 0x1600, kSysEv = 0x1680, kPerEv = 0x1700, kCMutex = 0x1780;
    call("nnosInitializeMutex", kCMutex, 1, 0);
    call("nnosLockMutex", kCMutex);
    call("nnosUnlockMutex", kCMutex);
    call("nnosFinalizeMutex", kCMutex);

    call("nnosInitializeEvent", kCEv, 0, 1);  // AutoClear
    CHECK(call("_ZN2nn2os12TryWaitEventEPNS0_9EventTypeE", kCEv) == 0);
    call("nnosSignalEvent", kCEv);
    call("nnosWaitEvent", kCEv);
    CHECK(call("_ZN2nn2os12TryWaitEventEPNS0_9EventTypeE", kCEv) == 0);
    call("nnosFinalizeEvent", kCEv);

    register_signaled_system_event(kSysEv);
    CHECK(call("_ZN2nn2os18TryWaitSystemEventEPNS0_15SystemEventTypeE", kSysEv) == 1);
    call("_ZN2nn2os15WaitSystemEventEPNS0_15SystemEventTypeE", kSysEv);
    CHECK(call("_ZN2nn2os20TimedWaitSystemEventEPNS0_15SystemEventTypeENS_8TimeSpanE", kSysEv, 0) == 1);

    register_periodic_event(kPerEv, 5'000'000);
    std::this_thread::sleep_for(std::chrono::milliseconds(12));
    CHECK(call("_ZN2nn2os18TryWaitSystemEventEPNS0_15SystemEventTypeE", kPerEv) == 1);
    CHECK(call("_ZN2nn2os18TryWaitSystemEventEPNS0_15SystemEventTypeE", kPerEv) == 0);

    // Display vsync event synced to notify_display_vsync() (wakes waiter promptly, preserves post-present signal, falls back at 60 Hz).
    constexpr GuestAddr kVsyncEv = 0x1800;
    register_vsync_event(kVsyncEv);
    {
        std::atomic<std::int64_t> wait_ms{-1};
        std::thread waiter = guest_thread([&] {
            const auto t0 = std::chrono::steady_clock::now();
            call("_ZN2nn2os15WaitSystemEventEPNS0_15SystemEventTypeE", kVsyncEv);
            wait_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        notify_display_vsync();
        waiter.join();
        CHECK(wait_ms >= 1 && wait_ms < 12);
        CHECK(call("_ZN2nn2os18TryWaitSystemEventEPNS0_15SystemEventTypeE", kVsyncEv) == 0);
    }
    {
        notify_display_vsync();
        const auto t0 = std::chrono::steady_clock::now();
        call("_ZN2nn2os15WaitSystemEventEPNS0_15SystemEventTypeE", kVsyncEv);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 2);
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        call("_ZN2nn2os15WaitSystemEventEPNS0_15SystemEventTypeE", kVsyncEv);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms >= 12 && ms <= 40);
    }
    // A late notify_display_vsync arriving right after a fallback wake must be absorbed instead of causing a burst.
    {
        notify_display_vsync();
        CHECK(call("_ZN2nn2os18TryWaitSystemEventEPNS0_15SystemEventTypeE", kVsyncEv) == 0);
    }
    // Switching target FPS to 120 Hz shortens the fallback cadence cleanly.
    {
        HostSettings hs = host_settings();
        const TargetFps saved_fps = hs.target_fps;
        hs.target_fps = TargetFps::Fps120;
        update_host_settings(hs, false);
        notify_display_vsync();
        call("_ZN2nn2os15WaitSystemEventEPNS0_15SystemEventTypeE", kVsyncEv);
        const auto t0 = std::chrono::steady_clock::now();
        call("_ZN2nn2os15WaitSystemEventEPNS0_15SystemEventTypeE", kVsyncEv);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms >= 6 && ms <= 25);
        hs.target_fps = saved_fps;
        update_host_settings(hs, false);
    }
}

}  // namespace

int main() {
    GuestMemory mem;
    CHECK(mem.commit(0, 0x20000));
    HleTable hle;
    register_nn_os_sync(hle);
    register_nn_os_thread(hle);
    Dispatcher d(mem, hle);
    g_mem = &mem, g_hle = &hle, g_dispatcher = &d;
    guest_thread_enter();  // this thread

    mutex_excludes_and_recurses();
    event_wakes_waiter_and_auto_clears();
    semaphore_and_queue_block_until_released();
    condition_variable_hands_over();
    create_start_wait();
    c_abi_events_and_system_events();
    return test_result("os_sync_test");
}

// nn::os time, sleep, memory heap and TLS slots (synchronisation is in nn_os_sync.cpp, threads in nn_os_thread.cpp).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <windows.h>

#include "runtime/hle.h"

namespace armsvr {
namespace {

constexpr std::uint64_t kTickHz = 19'200'000;  // Switch system tick frequency

void get_system_tick(GuestContext& c, GuestMemory&) {
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now().time_since_epoch()).count();
    c.x[0] = static_cast<std::uint64_t>(ns) / 1000 * kTickHz / 1'000'000;  // us * Hz / 1e6: no overflow for ~30 years
}

void get_system_tick_frequency(GuestContext& c, GuestMemory&) { c.x[0] = kTickHz; }

void sleep_thread(GuestContext& c, GuestMemory&) {  // nn::TimeSpan = int64 nanoseconds in X0
    const std::int64_t ns = static_cast<std::int64_t>(c.x[0]);
    if (ns <= 0) {
        std::this_thread::yield();
        return;
    }
    struct TimerGuard {
        HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */,
                                          TIMER_ALL_ACCESS);
        ~TimerGuard() {
            if (h) CloseHandle(h);
        }
    };
    thread_local TimerGuard timer;
    if (timer.h) {
        LARGE_INTEGER due{};
        due.QuadPart = -std::max<LONGLONG>(1, ns / 100);
        if (SetWaitableTimer(timer.h, &due, 0, nullptr, nullptr, FALSE)) {
            WaitForSingleObject(timer.h, INFINITE);
            return;
        }
    }
    std::this_thread::sleep_for(std::chrono::nanoseconds(ns));
}

// Memory heap: SetMemoryHeapSize reserves it, AllocateMemoryBlock carves 2 MiB-aligned blocks from it.
// shortcut: FreeMemoryBlock is not imported by ARMS; blocks are never returned (bump allocator).
constexpr GuestAddr kHeapBase = 0x2'0000'0000;           // 8 GiB, inside the GuestMemory reserve
constexpr std::uint64_t kHeapMax = 0x1'0000'0000;        // 4 GiB
constexpr std::uint64_t kBlockAlign = 0x20'0000;         // Switch memory block granularity
constexpr std::uint64_t kAppMemory = 3'285ull << 20;     // application pool reported to the game
constexpr std::uint64_t kResultOutOfMemory = (2 << 9) | 3;  // nn::Result(module os = 3, description 2)
std::uint64_t g_heap_size = 0, g_heap_used = 0;
std::mutex g_heap_lock;

void set_memory_heap_size(GuestContext& c, GuestMemory& m) {  // Result (size_t size)
    const std::uint64_t size = c.x[0];
    std::lock_guard<std::mutex> g(g_heap_lock);
    if (size > kHeapMax || size % kBlockAlign || size < g_heap_used || !m.commit(kHeapBase, size)) {
        c.x[0] = kResultOutOfMemory;
        return;
    }
    g_heap_size = size;
    c.x[0] = 0;
}

void allocate_memory_block(GuestContext& c, GuestMemory& m) {  // Result (uintptr_t* out, size_t size)
    const std::uint64_t out = c.x[0], size = (c.x[1] + kBlockAlign - 1) & ~(kBlockAlign - 1);
    std::lock_guard<std::mutex> g(g_heap_lock);
    if (!m.contains(out, 8) || size == 0 || size > g_heap_size - g_heap_used) {
        c.x[0] = kResultOutOfMemory;
        return;
    }
    m.write<std::uint64_t>(out, kHeapBase + g_heap_used);
    g_heap_used += size;
    c.x[0] = 0;
}

// MemoryInfo (confirmed by the game's own code: heap = f[0] - f[1] in the startup routine, f[1] - f[3] - f[4] in dumpMemoryInfo):
// f[0] total memory available to the application, f[1] total used (program + heap blocks + ...), f[2] heap size set,
// f[3] heap blocks allocated, f[4] program size, f[5] thread stacks, f[6] (int) thread count.
void query_memory_info(GuestContext& c, GuestMemory& m) {  // void (MemoryInfo* out)
    if (!m.contains(c.x[0], 7 * 8)) return;
    std::lock_guard<std::mutex> g(g_heap_lock);
    constexpr std::uint64_t kProgram = 0x1769000, kStacks = 1 << 20;
    const std::uint64_t info[7] = {kAppMemory, g_heap_used + kProgram + kStacks, g_heap_size, g_heap_used, kProgram, kStacks, 1};
    for (int i = 0; i < 7; ++i) m.write<std::uint64_t>(c.x[0] + i * 8, info[i]);
}

// TLS slots: Result AllocateTlsSlot(TlsSlot* out, void (*destructor)(uintptr_t)); TlsSlot is a 32-bit id.
// Values are per host thread (= per guest thread); a slot reads 0 in a thread that never set it.
// shortcut: destructors never run at thread exit; call them from nn_os_thread.cpp if the game relies on them.
std::atomic<std::uint32_t> g_next_tls{1};
thread_local std::unordered_map<std::uint32_t, std::uint64_t> t_tls;
void alloc_tls_slot(GuestContext& c, GuestMemory& m) {
    if (!m.contains(c.x[0], 4)) return void(c.x[0] = kResultOutOfMemory);
    m.write<std::uint32_t>(c.x[0], g_next_tls++);
    c.x[0] = 0;
}
void free_tls_slot(GuestContext& c, GuestMemory&) { t_tls.erase(static_cast<std::uint32_t>(c.x[0])); }
void get_tls_value(GuestContext& c, GuestMemory&) {
    auto it = t_tls.find(static_cast<std::uint32_t>(c.x[0]));
    c.x[0] = it == t_tls.end() ? 0 : it->second;
}
void set_tls_value(GuestContext& c, GuestMemory&) { t_tls[static_cast<std::uint32_t>(c.x[0])] = c.x[1]; }

}  // namespace

void register_nn_os(HleTable& t) {
    for (const char* n : {"_ZN2nn2os13GetSystemTickEv", "nnosGetSystemTick"}) t.add(n, get_system_tick);
    for (const char* n : {"_ZN2nn2os22GetSystemTickFrequencyEv", "nnosGetSystemTickFrequency"})
        t.add(n, get_system_tick_frequency);
    for (const char* n : {"_ZN2nn2os11SleepThreadENS_8TimeSpanE", "nnosSleepThread"}) t.add(n, sleep_thread);
    for (const char* n : {"_ZN2nn2os15AllocateTlsSlotEPNS0_7TlsSlotEPFvmE", "_ZN2nn2os18SdkAllocateTlsSlotEPNS0_7TlsSlotEPFvmE"})
        t.add(n, alloc_tls_slot);
    t.add("_ZN2nn2os11FreeTlsSlotENS0_7TlsSlotE", free_tls_slot);
    t.add("_ZN2nn2os11GetTlsValueENS0_7TlsSlotE", get_tls_value);
    t.add("_ZN2nn2os11SetTlsValueENS0_7TlsSlotEm", set_tls_value);
    t.add("_ZN2nn2os17SetMemoryHeapSizeEm", set_memory_heap_size);
    t.add("_ZN2nn2os19AllocateMemoryBlockEPmm", allocate_memory_block);
    t.add("_ZN2nn2os15QueryMemoryInfoEPNS0_10MemoryInfoE", query_memory_info);
}

}  // namespace armsvr

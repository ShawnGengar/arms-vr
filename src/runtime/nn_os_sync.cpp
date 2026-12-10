// nn::os synchronisation on real host threads: mutexes, condition variables, events, light events,
// semaphores, message queues, multi-wait and system events.
// A single mutex protects the host sync state, while each primitive uses its own condition variable
// so unblocking one primitive wakes only its own waiter(s).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <windows.h>

#include "runtime/hle.h"
#include "runtime/host_settings.h"
#include "runtime/nn_os_sync.h"

namespace armsvr {
namespace {

using Lock = std::unique_lock<std::mutex>;
std::mutex g_lock;
int g_live = 0, g_blocked = 0;  // guest threads alive / in an untimed wait

std::thread::id self() { return std::this_thread::get_id(); }

[[noreturn]] void deadlock(const char* what, GuestAddr obj) {
    log("guest deadlock: all %d guest threads wait with no timeout (this one in %s on 0x%llx)", g_live, what,
        static_cast<unsigned long long>(obj));
    std::fflush(nullptr);
    std::_Exit(2);
}
// Untimed wait. Counts as blocked; every 2 s with no wake-up it checks whether all live threads are blocked
// (a thread just woken would have left the count within microseconds, so this is a real deadlock).
struct WaitInfo { const char* what; GuestAddr obj; bool timed; std::chrono::steady_clock::time_point since; };
std::unordered_map<std::thread::id, WaitInfo> g_waits;  // who waits on what (under g_lock), for dump_guest_threads
template <class Pred> void wait_on(std::condition_variable& cv, int& waiters, Lock& lk, const char* what, GuestAddr obj, Pred ready) {
    if (ready()) return;
    ++g_blocked;
    ++waiters;
    g_waits[self()] = {what, obj, false, std::chrono::steady_clock::now()};
    while (!cv.wait_for(lk, std::chrono::seconds(2), ready))
        if (g_live > 0 && g_blocked >= g_live) deadlock(what, obj);
    g_waits.erase(self());
    --waiters;
    --g_blocked;
}
// Timed wait on a TimeSpan (ns); returns whether `ready` became true.
template <class Pred>
bool wait_for_on(std::condition_variable& cv, int& waiters, Lock& lk, std::int64_t ns, Pred ready, const char* what = "timed wait",
                 GuestAddr obj = 0) {
    if (ns <= 0) return ready();
    ++waiters;
    g_waits[self()] = {what, obj, true, std::chrono::steady_clock::now()};
    const bool ok = cv.wait_for(lk, std::chrono::nanoseconds(ns), ready);
    g_waits.erase(self());
    --waiters;
    return ok;
}
std::int64_t timespan(std::uint64_t x) { return static_cast<std::int64_t>(x); }

// ---- mutexes: InitializeMutex(MutexType*, bool recursive, int lock_level) ------------------------------------
// A mutex the game never initialised (zero-filled static) behaves as recursive rather than stopping.
struct Mutex { std::thread::id owner{}; int count = 0; bool recursive = true; int waiters = 0; std::condition_variable cv; };
std::unordered_map<GuestAddr, Mutex> g_mutexes;  // element references stay valid across rehashing

void mutex_init(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Mutex& mx = g_mutexes[c.x[0]];
    mx.owner = {};
    mx.count = 0;
    mx.recursive = (c.x[1] & 1) != 0;
}
void mutex_finalize(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    if (const auto it = g_mutexes.find(c.x[0]); it != g_mutexes.end() && it->second.waiters == 0) g_mutexes.erase(it);
}
void lock_mutex(Lock& lk, GuestContext& c, GuestAddr a) {
    Mutex& mx = g_mutexes[a];
    if (mx.count && mx.owner == self()) {
        if (!mx.recursive) throw GuestStop{"nn::os::LockMutex: this thread already holds the (non-recursive) mutex", c.x[30]};
        ++mx.count;
        return;
    }
    wait_on(mx.cv, mx.waiters, lk, "LockMutex", a, [&] { return mx.count == 0; });
    mx.owner = self();
    mx.count = 1;
}
Mutex& held_mutex(GuestContext& c, GuestAddr a, const char* what) {
    Mutex& mx = g_mutexes[a];
    if (!mx.count || mx.owner != self()) throw GuestStop{std::string("nn::os::") + what + " of a mutex this thread does not hold", c.x[30]};
    return mx;
}
void mutex_lock(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    lock_mutex(lk, c, c.x[0]);
}
void mutex_try_lock(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Mutex& mx = g_mutexes[c.x[0]];
    const bool mine = mx.count && mx.owner == self();
    if (mx.count == 0 || (mine && mx.recursive)) {
        mx.owner = self();
        ++mx.count;
        c.x[0] = 1;
    } else {
        c.x[0] = 0;
    }
}
void mutex_unlock(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Mutex& mx = held_mutex(c, c.x[0], "UnlockMutex");
    if (--mx.count == 0) {
        mx.owner = {};
        if (mx.waiters > 0) mx.cv.notify_one();
    }
}

// ---- condition variables: Wait(cv, mutex) releases the mutex completely and takes it back after --------------
struct Cv { int waiters = 0, permits = 0, sleep_waiters = 0; std::condition_variable cv; };
std::unordered_map<GuestAddr, Cv> g_cvs;
constexpr std::uint64_t kCvTimeout = 0, kCvNoTimeout = 1;  // nn::os::ConditionVariableStatus

bool cv_wait_impl(GuestContext& c, GuestAddr cva, GuestAddr mxa, std::int64_t ns /* <0: forever */) {
    Lock lk(g_lock);
    Mutex& mx = held_mutex(c, mxa, "WaitConditionVariable");
    const int depth = mx.count;
    mx.count = 0;
    mx.owner = {};
    if (mx.waiters > 0) mx.cv.notify_one();
    Cv& v = g_cvs[cva];
    ++v.waiters;
    const auto signalled = [&] { return v.permits > 0; };
    bool ok = true;
    if (ns < 0) wait_on(v.cv, v.sleep_waiters, lk, "WaitConditionVariable", cva, signalled);
    else ok = wait_for_on(v.cv, v.sleep_waiters, lk, ns, signalled, "WaitConditionVariable (timed)", cva);
    if (ok) --v.permits;
    --v.waiters;
    Mutex& mx2 = g_mutexes[mxa];
    wait_on(mx2.cv, mx2.waiters, lk, "WaitConditionVariable (re-locking the mutex)", mxa, [&] { return mx2.count == 0; });
    mx2.owner = self();
    mx2.count = depth;
    return ok;
}
void cv_init(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Cv& v = g_cvs[c.x[0]];
    v.waiters = 0;
    v.permits = 0;
}
void cv_finalize(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    if (const auto it = g_cvs.find(c.x[0]); it != g_cvs.end() && it->second.waiters == 0 && it->second.sleep_waiters == 0)
        g_cvs.erase(it);
}
void cv_signal(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Cv& v = g_cvs[c.x[0]];
    if (v.permits < v.waiters) {
        ++v.permits;
        v.cv.notify_one();
    }
}
void cv_broadcast(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Cv& v = g_cvs[c.x[0]];
    v.permits = v.waiters;
    if (v.waiters > 0) v.cv.notify_all();
}
void cv_wait(GuestContext& c, GuestMemory&) { cv_wait_impl(c, c.x[0], c.x[1], -1); }
void cv_timed_wait(GuestContext& c, GuestMemory&) {
    c.x[0] = cv_wait_impl(c, c.x[0], c.x[1], std::max<std::int64_t>(0, timespan(c.x[2]))) ? kCvNoTimeout : kCvTimeout;
}

// ---- events and light events: (Type*, bool signaled, EventClearMode) ---------------------------------------------
// nn::os::EventClearMode: 0 = ManualClear, 1 = AutoClear. An auto-clear event is consumed by the waiter it wakes.
struct Event { bool signaled = false, manual = true; int waiters = 0; std::condition_variable cv; };
std::unordered_map<GuestAddr, Event> g_events, g_light;
std::condition_variable g_mw_cv;
int g_mw_waiters = 0;

void notify_event(std::unordered_map<GuestAddr, Event>& map, Event& e) {
    if (e.waiters > 0) {
        if (e.manual) e.cv.notify_all();
        else e.cv.notify_one();
    }
    if (&map == &g_events && g_mw_waiters > 0) g_mw_cv.notify_all();
}
void ev_init(std::unordered_map<GuestAddr, Event>& map, GuestContext& c) {
    Lock lk(g_lock);
    Event& e = map[c.x[0]];
    e.signaled = (c.x[1] & 1) != 0;
    e.manual = static_cast<std::uint32_t>(c.x[2]) == 0;
    if (e.signaled) notify_event(map, e);
}
bool take(Event& e) {
    if (!e.signaled) return false;
    if (!e.manual) e.signaled = false;
    return true;
}
template <std::unordered_map<GuestAddr, Event>& M> void e_init(GuestContext& c, GuestMemory&) { ev_init(M, c); }
template <std::unordered_map<GuestAddr, Event>& M> void e_finalize(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    if (const auto it = M.find(c.x[0]); it != M.end() && it->second.waiters == 0) M.erase(it);
}
template <std::unordered_map<GuestAddr, Event>& M> void e_signal(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Event& e = M[c.x[0]];
    e.signaled = true;
    notify_event(M, e);
}
template <std::unordered_map<GuestAddr, Event>& M> void e_clear(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    M[c.x[0]].signaled = false;
}
template <std::unordered_map<GuestAddr, Event>& M> void e_wait(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Event& e = M[c.x[0]];
    wait_on(e.cv, e.waiters, lk, &M == &g_events ? "WaitEvent" : "WaitLightEvent", c.x[0], [&] { return take(e); });
}
template <std::unordered_map<GuestAddr, Event>& M> void e_try_wait(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    c.x[0] = take(M[c.x[0]]);
}
template <std::unordered_map<GuestAddr, Event>& M> void e_timed_wait(GuestContext& c, GuestMemory&) {  // (Type*, TimeSpan)
    Lock lk(g_lock);
    Event& e = M[c.x[0]];
    c.x[0] = wait_for_on(e.cv, e.waiters, lk, timespan(c.x[1]), [&] { return take(e); },
                         &M == &g_events ? "TimedWaitEvent" : "TimedWaitLightEvent", c.x[0]);
}

// ---- semaphores: (SemaphoreType*, int initial, int max) -----------------------------------------------------------
struct Sema { std::int32_t count = 0, max = 0; int waiters = 0; std::condition_variable cv; };
std::unordered_map<GuestAddr, Sema> g_semas;
void sem_init(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Sema& s = g_semas[c.x[0]];
    s.count = static_cast<std::int32_t>(c.x[1]);
    s.max = static_cast<std::int32_t>(c.x[2]);
    if (s.count > 0 && s.waiters > 0) s.cv.notify_all();
}
void sem_finalize(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    if (const auto it = g_semas.find(c.x[0]); it != g_semas.end() && it->second.waiters == 0) g_semas.erase(it);
}
void sem_acquire(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Sema& s = g_semas[c.x[0]];
    wait_on(s.cv, s.waiters, lk, "AcquireSemaphore", c.x[0], [&] { return s.count > 0; });
    --s.count;
}
void sem_release(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Sema& s = g_semas[c.x[0]];
    if (s.max <= 0 || s.count < s.max) ++s.count;
    if (s.count > 0 && s.waiters > 0) s.cv.notify_one();
}

// ---- message queues: (MessageQueueType* mq, uintptr_t* buffer, size_t capacity) ------------------------------------
struct Queue { std::uint64_t capacity = 0; std::deque<std::uint64_t> items; int put_waiters = 0, get_waiters = 0; std::condition_variable not_full, not_empty; };
std::unordered_map<GuestAddr, Queue> g_queues;

void mq_init(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Queue& q = g_queues[c.x[0]];
    q.capacity = c.x[2];
    q.items.clear();
}
void mq_finalize(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    if (const auto it = g_queues.find(c.x[0]); it != g_queues.end() && it->second.put_waiters == 0 && it->second.get_waiters == 0)
        g_queues.erase(it);
}
// (mq, value): blocking (send/jam) or try (returns whether it fit)
template <bool Front, bool Block> void mq_put(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    Queue& q = g_queues[c.x[0]];
    const auto room = [&] { return q.items.size() < q.capacity; };
    if (Block) wait_on(q.not_full, q.put_waiters, lk, Front ? "JamMessageQueue (full)" : "SendMessageQueue (full)", c.x[0], room);
    else if (!room()) return void(c.x[0] = 0);
    Front ? q.items.push_front(c.x[1]) : q.items.push_back(c.x[1]);
    if (q.get_waiters > 0) q.not_empty.notify_one();
    c.x[0] = 1;
}
template <bool Block> void mq_get(GuestContext& c, GuestMemory& m) {  // (uintptr_t* out, MessageQueueType* mq)
    Lock lk(g_lock);
    Queue& q = g_queues[c.x[1]];
    const auto any = [&] { return !q.items.empty(); };
    if (Block) wait_on(q.not_empty, q.get_waiters, lk, "ReceiveMessageQueue (empty)", c.x[1], any);
    else if (!any()) return void(c.x[0] = 0);
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], q.items.front());
    q.items.pop_front();
    if (q.put_waiters > 0) q.not_full.notify_one();
    c.x[0] = 1;
}

// ---- multi-wait over events (the only holder kind ARMS imports). WaitAny does not clear the event. -----------
struct Holder { GuestAddr event = 0, multi = 0; std::uint64_t order = 0; };
std::unordered_map<GuestAddr, Holder> g_holders;
std::uint64_t g_link_order = 0;
void mw_nop(GuestContext&, GuestMemory&) {}
void holder_init(GuestContext& c, GuestMemory&) {  // (MultiWaitHolderType*, EventType*)
    Lock lk(g_lock);
    g_holders[c.x[0]] = {c.x[1], 0, 0};
}
void holder_finalize(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    g_holders.erase(c.x[0]);
}
void holder_link(GuestContext& c, GuestMemory&) {  // (MultiWaitType*, MultiWaitHolderType*)
    Lock lk(g_lock);
    g_holders[c.x[1]].multi = c.x[0];
    g_holders[c.x[1]].order = ++g_link_order;
}
void holder_unlink(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    g_holders[c.x[0]].multi = 0;
}
void multi_finalize(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    for (auto& [h, hd] : g_holders)
        if (hd.multi == c.x[0]) hd.multi = 0;
}
void wait_any(GuestContext& c, GuestMemory&) {  // MultiWaitHolderType* WaitAny(MultiWaitType*): first linked one signalled
    Lock lk(g_lock);
    const GuestAddr mw = c.x[0];
    GuestAddr found = 0;
    wait_on(g_mw_cv, g_mw_waiters, lk, "WaitAny", mw, [&] {
        std::uint64_t best = ~0ull;
        for (const auto& [h, hd] : g_holders) {
            if (hd.multi != mw || hd.order >= best) continue;
            auto e = g_events.find(hd.event);
            if (e != g_events.end() && e->second.signaled) found = h, best = hd.order;
        }
        return found != 0;
    });
    c.x[0] = found;
}

// ---- system events: display vsync (synced to host present), periodic (audio renderer updates) and pre-signaled async events
void vsync_period_and_grace(std::int64_t& period_ns, std::int64_t& grace_ns) {
    const std::uint32_t hz = host_target_fps_hz();
    if (hz == 0) {
        // Unlocked target FPS: use a short 240 Hz fallback so boot/loading never stalls if present hasn't run yet.
        period_ns = 4'166'667LL;
        grace_ns = 1'000'000LL;
        return;
    }
    period_ns = (1'000'000'000LL + static_cast<std::int64_t>(hz) / 2) / static_cast<std::int64_t>(hz);
    grace_ns = std::min<std::int64_t>(4'000'000LL, period_ns / 4);
}
struct VsyncEventState {
    std::uint64_t last_seen_seq = 0;
    std::int64_t last_wake_ns = 0;
    bool woke_by_fallback = false;
};
std::unordered_map<GuestAddr, VsyncEventState> g_vsync_events;
std::uint64_t g_vsync_seq = 0;
std::int64_t g_last_vsync_present_ns = 0;
std::condition_variable g_vsync_cv;
int g_vsync_waiters = 0;

// Consumes a pending notify_display_vsync() signal for `st`. If the previous wake came from the fallback timeout and
// this late present signal arrived within half a period of that fallback wake, absorb it silently to prevent a
// zero-delay double-wake burst and return false so the caller keeps waiting for the next frame.
bool try_consume_vsync_signal(VsyncEventState& st, std::int64_t period_ns) {
    if (g_vsync_seq <= st.last_seen_seq) return false;
    if (st.woke_by_fallback && g_last_vsync_present_ns - st.last_wake_ns < period_ns / 2) {
        st.last_seen_seq = g_vsync_seq;
        st.woke_by_fallback = false;
        return false;
    }
    st.last_seen_seq = g_vsync_seq;
    st.last_wake_ns = g_last_vsync_present_ns;
    st.woke_by_fallback = false;
    return true;
}

std::unordered_map<GuestAddr, std::int64_t> g_periodic_events;  // event -> period in ns
std::unordered_map<GuestAddr, std::int64_t> g_periodic_last_tick;  // last tick index observed via Wait / TryWait
std::unordered_set<GuestAddr> g_signaled_system_events;
std::condition_variable g_never_cv;
int g_never_waiters = 0;
std::int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::chrono::steady_clock::time_point tp_from_ns(std::int64_t ns) {
    return std::chrono::steady_clock::time_point(
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::nanoseconds(ns)));
}
// Sleeps until the next period boundary of the steady clock using a high-resolution Windows waitable timer.
void wait_periodic(std::int64_t period_ns) {
    using namespace std::chrono;
    const auto now_ns = steady_now_ns();
    const std::int64_t rem_ns = period_ns - (now_ns % period_ns);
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
        due.QuadPart = -std::max<LONGLONG>(1, rem_ns / 100);
        if (SetWaitableTimer(timer.h, &due, 0, nullptr, nullptr, FALSE)) {
            WaitForSingleObject(timer.h, INFINITE);
            return;
        }
    }
    std::this_thread::sleep_for(nanoseconds(rem_ns));
}
std::int64_t period_of(GuestAddr e) {  // 0: not periodic
    Lock lk(g_lock);
    const auto it = g_periodic_events.find(e);
    return it == g_periodic_events.end() ? 0 : it->second;
}
void system_event_destroy(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    g_vsync_events.erase(c.x[0]);
    g_periodic_events.erase(c.x[0]);
    g_periodic_last_tick.erase(c.x[0]);
    g_signaled_system_events.erase(c.x[0]);
}
void system_event_wait(GuestContext& c, GuestMemory&) {
    {
        Lock lk(g_lock);
        if (g_signaled_system_events.count(c.x[0])) return;
        if (auto vit = g_vsync_events.find(c.x[0]); vit != g_vsync_events.end()) {
            const GuestAddr ev = c.x[0];
            std::int64_t period_ns = 0, grace_ns = 0;
            vsync_period_and_grace(period_ns, grace_ns);
            if (try_consume_vsync_signal(vit->second, period_ns)) return;
            const std::int64_t base_ns = std::max(vit->second.last_wake_ns, g_last_vsync_present_ns);
            const std::int64_t fallback_ns = base_ns + period_ns + (g_vsync_seq > 0 ? grace_ns : 0);
            const std::int64_t now = steady_now_ns();
            if (now >= fallback_ns) {
                vit->second.last_wake_ns = now;
                vit->second.woke_by_fallback = true;
                return;
            }
            ++g_vsync_waiters;
            g_waits[self()] = {"WaitSystemEvent (vsync)", ev, true, std::chrono::steady_clock::now()};
            for (;;) {
                const std::uint64_t wait_seq = g_vsync_seq;
                g_vsync_cv.wait_until(lk, tp_from_ns(fallback_ns), [&] {
                    return g_vsync_seq > wait_seq || g_vsync_events.find(ev) == g_vsync_events.end();
                });
                vit = g_vsync_events.find(ev);
                if (vit == g_vsync_events.end()) break;
                if (g_vsync_seq > wait_seq) {
                    if (try_consume_vsync_signal(vit->second, period_ns)) break;
                    if (steady_now_ns() >= fallback_ns) {
                        vit->second.last_wake_ns = steady_now_ns();
                        vit->second.woke_by_fallback = true;
                        break;
                    }
                    continue;
                }
                vit->second.last_wake_ns = steady_now_ns();
                vit->second.woke_by_fallback = true;
                break;
            }
            g_waits.erase(self());
            --g_vsync_waiters;
            return;
        }
    }
    if (const std::int64_t period = period_of(c.x[0])) {
        const std::int64_t p = std::max<std::int64_t>(1, period);
        {
            Lock lk(g_lock);
            const std::int64_t tick = steady_now_ns() / p;
            const auto lit = g_periodic_last_tick.find(c.x[0]);
            if (lit != g_periodic_last_tick.end() && tick > lit->second) {
                lit->second = tick;
                return;
            }
        }
        wait_periodic(p);
        Lock lk(g_lock);
        g_periodic_last_tick[c.x[0]] = steady_now_ns() / p;
        return;
    }
    Lock lk(g_lock);  // nothing on the host signals other system events: this thread waits for good
    wait_on(g_never_cv, g_never_waiters, lk, "WaitSystemEvent (never signalled by the HLE)", c.x[0], [] { return false; });
}
void system_event_try_wait(GuestContext& c, GuestMemory&) {
    Lock lk(g_lock);
    if (g_signaled_system_events.count(c.x[0])) {
        c.x[0] = 1;
        return;
    }
    if (const auto vit = g_vsync_events.find(c.x[0]); vit != g_vsync_events.end()) {
        std::int64_t period_ns = 0, grace_ns = 0;
        vsync_period_and_grace(period_ns, grace_ns);
        if (try_consume_vsync_signal(vit->second, period_ns)) {
            c.x[0] = 1;
            return;
        }
        if (g_vsync_seq == 0 && steady_now_ns() >= vit->second.last_wake_ns + period_ns) {
            vit->second.last_wake_ns = steady_now_ns();
            vit->second.woke_by_fallback = true;
            c.x[0] = 1;
            return;
        }
        c.x[0] = 0;
        return;
    }
    if (const auto it = g_periodic_events.find(c.x[0]); it != g_periodic_events.end()) {
        const std::int64_t period = std::max<std::int64_t>(1, it->second);
        const std::int64_t tick = steady_now_ns() / period;
        const auto lit = g_periodic_last_tick.find(c.x[0]);
        if (lit == g_periodic_last_tick.end() || tick > lit->second) {
            g_periodic_last_tick[c.x[0]] = tick;
            c.x[0] = 1;
            return;
        }
    }
    c.x[0] = 0;
}
void system_event_timed_wait(GuestContext& c, GuestMemory&) {  // (SystemEventType*, TimeSpan)
    {
        Lock lk(g_lock);
        if (g_signaled_system_events.count(c.x[0])) return void(c.x[0] = 1);
        if (auto vit = g_vsync_events.find(c.x[0]); vit != g_vsync_events.end()) {
            const GuestAddr ev = c.x[0];
            std::int64_t period_ns = 0, grace_ns = 0;
            vsync_period_and_grace(period_ns, grace_ns);
            if (try_consume_vsync_signal(vit->second, period_ns)) return void(c.x[0] = 1);
            const std::int64_t now = steady_now_ns();
            const std::int64_t timeout_ns = std::max<std::int64_t>(0, timespan(c.x[1]));
            const std::int64_t base_ns = std::max(vit->second.last_wake_ns, g_last_vsync_present_ns);
            const std::int64_t fallback_ns = base_ns + period_ns + (g_vsync_seq > 0 ? grace_ns : 0);
            if (now >= fallback_ns) {
                vit->second.last_wake_ns = now;
                vit->second.woke_by_fallback = true;
                return void(c.x[0] = 1);
            }
            if (timeout_ns == 0) return void(c.x[0] = 0);
            const std::int64_t deadline_ns = std::min(fallback_ns, now + timeout_ns);
            ++g_vsync_waiters;
            g_waits[self()] = {"TimedWaitSystemEvent (vsync)", ev, true, std::chrono::steady_clock::now()};
            std::uint64_t result = 0;
            for (;;) {
                const std::uint64_t wait_seq = g_vsync_seq;
                const bool signaled = g_vsync_cv.wait_until(lk, tp_from_ns(deadline_ns), [&] {
                    return g_vsync_seq > wait_seq || g_vsync_events.find(ev) == g_vsync_events.end();
                });
                vit = g_vsync_events.find(ev);
                if (vit == g_vsync_events.end()) {
                    result = 0;
                    break;
                }
                if (signaled && g_vsync_seq > wait_seq) {
                    if (try_consume_vsync_signal(vit->second, period_ns)) {
                        result = 1;
                        break;
                    }
                    const std::int64_t after = steady_now_ns();
                    if (after >= deadline_ns) {
                        if (after >= fallback_ns) {
                            vit->second.last_wake_ns = after;
                            vit->second.woke_by_fallback = true;
                            result = 1;
                        }
                        break;
                    }
                    continue;
                }
                const std::int64_t after = steady_now_ns();
                if (after >= fallback_ns) {
                    vit->second.last_wake_ns = after;
                    vit->second.woke_by_fallback = true;
                    result = 1;
                }
                break;
            }
            g_waits.erase(self());
            --g_vsync_waiters;
            return void(c.x[0] = result);
        }
    }
    if (const std::int64_t period = period_of(c.x[0])) {
        const std::int64_t p = std::max<std::int64_t>(1, period);
        {
            Lock lk(g_lock);
            const std::int64_t tick = steady_now_ns() / p;
            const auto lit = g_periodic_last_tick.find(c.x[0]);
            if (lit != g_periodic_last_tick.end() && tick > lit->second) {
                lit->second = tick;
                return void(c.x[0] = 1);
            }
        }
        if (p > timespan(c.x[1])) {  // the next tick would come after the timeout
            std::this_thread::sleep_for(std::chrono::nanoseconds(std::max<std::int64_t>(0, timespan(c.x[1]))));
            return void(c.x[0] = 0);
        }
        wait_periodic(p);
        Lock lk(g_lock);
        g_periodic_last_tick[c.x[0]] = steady_now_ns() / p;
        return void(c.x[0] = 1);
    }
    Lock lk(g_lock);
    c.x[0] = wait_for_on(g_never_cv, g_never_waiters, lk, timespan(c.x[1]), [] { return false; }, "TimedWaitSystemEvent", c.x[0]);
}

}  // namespace

void register_periodic_event(GuestAddr event, std::int64_t period_ns) {
    Lock lk(g_lock);
    g_vsync_events.erase(event);
    g_periodic_events[event] = period_ns;
    g_periodic_last_tick[event] = steady_now_ns() / std::max<std::int64_t>(1, period_ns);
}
void register_vsync_event(GuestAddr event) {
    Lock lk(g_lock);
    g_periodic_events.erase(event);
    g_periodic_last_tick.erase(event);
    g_vsync_events[event] = {g_vsync_seq, steady_now_ns(), false};
}
void notify_display_vsync(std::int64_t present_ns) {
    Lock lk(g_lock);
    if (present_ns <= 0) present_ns = steady_now_ns();
    ++g_vsync_seq;
    g_last_vsync_present_ns = present_ns;
    if (g_vsync_waiters > 0) g_vsync_cv.notify_all();
}
void register_signaled_system_event(GuestAddr event) {
    if (!event) return;
    Lock lk(g_lock);
    g_signaled_system_events.insert(event);
}
void guest_thread_enter() {
    Lock lk(g_lock);
    ++g_live;
}
void guest_thread_leave() {
    Lock lk(g_lock);
    --g_live;
}

void register_nn_os_sync(HleTable& t) {
    for (const char* n : {"_ZN2nn2os15InitializeMutexEPNS0_9MutexTypeEbi", "nnosInitializeMutex"}) t.add(n, mutex_init);
    for (const char* n : {"_ZN2nn2os9LockMutexEPNS0_9MutexTypeE", "nnosLockMutex"}) t.add(n, mutex_lock);
    for (const char* n : {"_ZN2nn2os11UnlockMutexEPNS0_9MutexTypeE", "nnosUnlockMutex"}) t.add(n, mutex_unlock);
    t.add("_ZN2nn2os12TryLockMutexEPNS0_9MutexTypeE", mutex_try_lock);
    for (const char* n : {"_ZN2nn2os13FinalizeMutexEPNS0_9MutexTypeE", "nnosFinalizeMutex"}) t.add(n, mutex_finalize);

    t.add("_ZN2nn2os27InitializeConditionVariableEPNS0_21ConditionVariableTypeE", cv_init);
    t.add("_ZN2nn2os25FinalizeConditionVariableEPNS0_21ConditionVariableTypeE", cv_finalize);
    t.add("_ZN2nn2os23SignalConditionVariableEPNS0_21ConditionVariableTypeE", cv_signal);
    t.add("_ZN2nn2os26BroadcastConditionVariableEPNS0_21ConditionVariableTypeE", cv_broadcast);
    t.add("_ZN2nn2os21WaitConditionVariableEPNS0_21ConditionVariableTypeEPNS0_9MutexTypeE", cv_wait);
    t.add("_ZN2nn2os26TimedWaitConditionVariableEPNS0_21ConditionVariableTypeEPNS0_9MutexTypeENS_8TimeSpanE", cv_timed_wait);

    for (const char* n : {"_ZN2nn2os15InitializeEventEPNS0_9EventTypeEbNS0_14EventClearModeE", "nnosInitializeEvent"})
        t.add(n, e_init<g_events>);
    for (const char* n : {"_ZN2nn2os13FinalizeEventEPNS0_9EventTypeE", "nnosFinalizeEvent"}) t.add(n, e_finalize<g_events>);
    for (const char* n : {"_ZN2nn2os11SignalEventEPNS0_9EventTypeE", "nnosSignalEvent"}) t.add(n, e_signal<g_events>);
    for (const char* n : {"_ZN2nn2os10ClearEventEPNS0_9EventTypeE", "nnosClearEvent"}) t.add(n, e_clear<g_events>);
    for (const char* n : {"_ZN2nn2os9WaitEventEPNS0_9EventTypeE", "nnosWaitEvent"}) t.add(n, e_wait<g_events>);
    for (const char* n : {"_ZN2nn2os12TryWaitEventEPNS0_9EventTypeE", "nnosTryWaitEvent"}) t.add(n, e_try_wait<g_events>);
    for (const char* n : {"_ZN2nn2os14TimedWaitEventEPNS0_9EventTypeENS_8TimeSpanE", "nnosTimedWaitEvent"})
        t.add(n, e_timed_wait<g_events>);

    t.add("_ZN2nn2os20InitializeLightEventEPNS0_14LightEventTypeEbNS0_14EventClearModeE", e_init<g_light>);
    t.add("_ZN2nn2os18FinalizeLightEventEPNS0_14LightEventTypeE", e_finalize<g_light>);
    t.add("_ZN2nn2os16SignalLightEventEPNS0_14LightEventTypeE", e_signal<g_light>);
    t.add("_ZN2nn2os15ClearLightEventEPNS0_14LightEventTypeE", e_clear<g_light>);
    t.add("_ZN2nn2os14WaitLightEventEPNS0_14LightEventTypeE", e_wait<g_light>);
    t.add("_ZN2nn2os17TryWaitLightEventEPNS0_14LightEventTypeE", e_try_wait<g_light>);
    t.add("_ZN2nn2os19TimedWaitLightEventEPNS0_14LightEventTypeENS_8TimeSpanE", e_timed_wait<g_light>);

    t.add("_ZN2nn2os19InitializeSemaphoreEPNS0_13SemaphoreTypeEii", sem_init);
    t.add("_ZN2nn2os17FinalizeSemaphoreEPNS0_13SemaphoreTypeE", sem_finalize);
    t.add("_ZN2nn2os16AcquireSemaphoreEPNS0_13SemaphoreTypeE", sem_acquire);
    t.add("_ZN2nn2os16ReleaseSemaphoreEPNS0_13SemaphoreTypeE", sem_release);

    t.add("_ZN2nn2os22InitializeMessageQueueEPNS0_16MessageQueueTypeEPmm", mq_init);
    t.add("_ZN2nn2os20FinalizeMessageQueueEPNS0_16MessageQueueTypeE", mq_finalize);
    t.add("_ZN2nn2os16SendMessageQueueEPNS0_16MessageQueueTypeEm", mq_put<false, true>);
    t.add("_ZN2nn2os19TrySendMessageQueueEPNS0_16MessageQueueTypeEm", mq_put<false, false>);
    t.add("_ZN2nn2os15JamMessageQueueEPNS0_16MessageQueueTypeEm", mq_put<true, true>);
    t.add("_ZN2nn2os18TryJamMessageQueueEPNS0_16MessageQueueTypeEm", mq_put<true, false>);
    t.add("_ZN2nn2os19ReceiveMessageQueueEPmPNS0_16MessageQueueTypeE", mq_get<true>);
    t.add("_ZN2nn2os22TryReceiveMessageQueueEPmPNS0_16MessageQueueTypeE", mq_get<false>);

    t.add("_ZN2nn2os19InitializeMultiWaitEPNS0_13MultiWaitTypeE", mw_nop);
    t.add("_ZN2nn2os17FinalizeMultiWaitEPNS0_13MultiWaitTypeE", multi_finalize);
    t.add("_ZN2nn2os25InitializeMultiWaitHolderEPNS0_19MultiWaitHolderTypeEPNS0_9EventTypeE", holder_init);
    t.add("_ZN2nn2os23FinalizeMultiWaitHolderEPNS0_19MultiWaitHolderTypeE", holder_finalize);
    t.add("_ZN2nn2os19LinkMultiWaitHolderEPNS0_13MultiWaitTypeEPNS0_19MultiWaitHolderTypeE", holder_link);
    t.add("_ZN2nn2os21UnlinkMultiWaitHolderEPNS0_19MultiWaitHolderTypeE", holder_unlink);
    t.add("_ZN2nn2os7WaitAnyEPNS0_13MultiWaitTypeE", wait_any);

    t.add("_ZN2nn2os18DestroySystemEventEPNS0_15SystemEventTypeE", system_event_destroy);
    t.add("_ZN2nn2os15WaitSystemEventEPNS0_15SystemEventTypeE", system_event_wait);
    t.add("_ZN2nn2os18TryWaitSystemEventEPNS0_15SystemEventTypeE", system_event_try_wait);
    t.add("_ZN2nn2os20TimedWaitSystemEventEPNS0_15SystemEventTypeENS_8TimeSpanE", system_event_timed_wait);
}

}  // namespace armsvr

namespace armsvr {
std::string describe_wait(std::thread::id id) {
    std::unique_lock<std::mutex> lk(g_lock, std::try_to_lock);
    if (!lk.owns_lock()) return "(sync state busy)";
    const auto it = g_waits.find(id);
    if (it == g_waits.end()) return "running or sleeping";
    char b[160];
    std::snprintf(b, sizeof b, "%s on 0x%llx for %lld ms%s", it->second.what, static_cast<unsigned long long>(it->second.obj),
                  static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - it->second.since).count()),
                  it->second.timed ? " (timed)" : "");
    return b;
}
}  // namespace armsvr

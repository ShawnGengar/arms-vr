#pragma once
#include <string>
#include <thread>
// Internal API shared by the nn::os modules (nn_os_sync.cpp, nn_os_thread.cpp) and the app.
#include "core/guest.h"

namespace armsvr {

// Marks a SystemEventType as the display vsync: waiting on it wakes when DesktopWindow finishes present
// (with a 60 Hz fallback when no present is running).
void register_vsync_event(GuestAddr event);
// Signals any guest thread waiting on the display vsync event after a host present completes.
void notify_display_vsync(std::int64_t present_ns = 0);
// Same for any period: WaitSystemEvent on it sleeps to the next multiple of period_ns (audio renderer updates, 5 ms).
void register_periodic_event(GuestAddr event, std::int64_t period_ns);
// Marks a SystemEvent / SystemEventType as immediately signaled (e.g., completed async account operations).
void register_signaled_system_event(GuestAddr event);

// Live guest threads, for deadlock detection: when every live thread sits in an untimed nn::os wait,
// nobody can wake them and the process reports it and exits instead of hanging.
// Every host thread that runs guest code calls enter() before and leave() after.
void guest_thread_enter();
void guest_thread_leave();

// The GuestContext running on this host thread (for the fault handler); nullptr outside guest code.
// Called once just before the process exits (main finished or a guest thread stopped): used to print statistics.
void set_exit_hook(void (*hook)(const char* why));
void run_exit_hook(const char* why);

// Diagnostics: logs the last known pc / lr / sp of every live guest thread (racy reads, good enough to see where each waits).
void dump_guest_threads();
std::string describe_wait(std::thread::id id);  // "WaitEvent on 0x... for N ms", or "running or sleeping"

GuestContext* current_guest_context();
void set_current_guest_context(GuestContext* c);

}  // namespace armsvr

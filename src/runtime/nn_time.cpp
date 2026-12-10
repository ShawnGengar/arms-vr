// nn::time on the host clock. shortcut: the time zone is UTC (no zone database); switch the calendar
// conversions to the Windows time zone when the game shows a local clock.
#include <chrono>
#include <ctime>

#include "runtime/hle.h"

namespace armsvr {
namespace {

bool g_initialized = false;

// Result values are plain 0 (success). PosixTime is an int64 of seconds since 1970.
std::int64_t now_posix() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

void initialize(GuestContext& c, GuestMemory&) { g_initialized = true, c.x[0] = 0; }
void finalize(GuestContext& c, GuestMemory&) { g_initialized = false, c.x[0] = 0; }
void is_initialized(GuestContext& c, GuestMemory&) { c.x[0] = g_initialized; }
void accuracy_sufficient(GuestContext& c, GuestMemory&) { c.x[0] = 1; }

void get_current_time(GuestContext& c, GuestMemory& m) {  // Result (PosixTime* out)
    if (!m.contains(c.x[0], 8)) return void(c.x[0] = 0x202);
    m.write<std::int64_t>(c.x[0], now_posix());
    c.x[0] = 0;
}

// CalendarTime { int16 year; int8 month, day, hour, minute, second; } (month/day 1-based)
std::int64_t from_calendar(GuestMemory& m, GuestAddr a) {
    std::tm t{};
    t.tm_year = m.read<std::int16_t>(a) - 1900;
    t.tm_mon = m.read<std::int8_t>(a + 2) - 1;
    t.tm_mday = m.read<std::int8_t>(a + 3);
    t.tm_hour = m.read<std::int8_t>(a + 4);
    t.tm_min = m.read<std::int8_t>(a + 5);
    t.tm_sec = m.read<std::int8_t>(a + 6);
    return _mkgmtime(&t);
}

void to_calendar_time(GuestContext& c, GuestMemory& m) {  // Result (CalendarTime*, CalendarAdditionalInfo*, const PosixTime&)
    const GuestAddr cal = c.x[0], info = c.x[1], posix = c.x[2];
    if (!m.contains(cal, 8) || (info && !m.contains(info, 0x18)) || !m.contains(posix, 8)) return void(c.x[0] = 0x202);
    const std::time_t t = static_cast<std::time_t>(m.read<std::int64_t>(posix));
    std::tm tm{};
    if (gmtime_s(&tm, &t) != 0) return void(c.x[0] = 0x202);
    m.write<std::int16_t>(cal, static_cast<std::int16_t>(tm.tm_year + 1900));
    m.write<std::int8_t>(cal + 2, static_cast<std::int8_t>(tm.tm_mon + 1));
    m.write<std::int8_t>(cal + 3, static_cast<std::int8_t>(tm.tm_mday));
    m.write<std::int8_t>(cal + 4, static_cast<std::int8_t>(tm.tm_hour));
    m.write<std::int8_t>(cal + 5, static_cast<std::int8_t>(tm.tm_min));
    m.write<std::int8_t>(cal + 6, static_cast<std::int8_t>(tm.tm_sec));
    if (info) {  // { int32 dayOfWeek; int32 dayOfYear; TimeZone { char name[8]; bool dst; int utcOffset; } }
        std::memset(m.host(info), 0, 0x18);
        m.write<std::int32_t>(info, tm.tm_wday);
        m.write<std::int32_t>(info + 4, tm.tm_yday);
        std::memcpy(m.host(info + 8), "UTC", 4);
    }
    c.x[0] = 0;
}

void to_posix_time(GuestContext& c, GuestMemory& m) {  // Result (int* outCount, PosixTime* out, int outMax, const CalendarTime&)
    const GuestAddr count = c.x[0], out = c.x[1], cal = c.x[3];
    if (!m.contains(count, 4) || !m.contains(out, 8) || !m.contains(cal, 8) || static_cast<std::int32_t>(c.x[2]) < 1)
        return void(c.x[0] = 0x202);
    m.write<std::int32_t>(count, 1);
    m.write<std::int64_t>(out, from_calendar(m, cal));
    c.x[0] = 0;
}

void to_posix_time_from_utc(GuestContext& c, GuestMemory& m) {  // PosixTime (const CalendarTime&)
    c.x[0] = m.contains(c.x[0], 8) ? static_cast<std::uint64_t>(from_calendar(m, c.x[0])) : 0;
}

}  // namespace

void register_nn_time(HleTable& t) {
    t.add("_ZN2nn4time10InitializeEv", initialize);
    t.add("_ZN2nn4time8FinalizeEv", finalize);
    t.add("_ZN2nn4time13IsInitializedEv", is_initialized);
    t.add("_ZN2nn4time26StandardNetworkSystemClock20IsAccuracySufficientEv", accuracy_sufficient);
    t.add("_ZN2nn4time23StandardUserSystemClock14GetCurrentTimeEPNS0_9PosixTimeE", get_current_time);
    t.add("_ZN2nn4time26StandardNetworkSystemClock14GetCurrentTimeEPNS0_9PosixTimeE", get_current_time);
    t.add("_ZN2nn4time14ToCalendarTimeEPNS0_12CalendarTimeEPNS0_22CalendarAdditionalInfoERKNS0_9PosixTimeE", to_calendar_time);
    t.add("_ZN2nn4time11ToPosixTimeEPiPNS0_9PosixTimeEiRKNS0_12CalendarTimeE", to_posix_time);
    t.add("_ZN2nn4time18ToPosixTimeFromUtcERKNS0_12CalendarTimeE", to_posix_time_from_utc);
}

}  // namespace armsvr

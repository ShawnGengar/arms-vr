// nn::oe (application environment: focus, performance mode, launch parameters, version).
// A PC session is always "in focus, docked, no launch parameters, no system notifications".
#include <iterator>

#include "runtime/hle.h"
#include "runtime/host_settings.h"

namespace armsvr {
namespace {

void nop(GuestContext&, GuestMemory&) {}
void ret_false(GuestContext& c, GuestMemory&) { c.x[0] = 0; }

constexpr std::uint32_t kOperationModeConsole = 1;  // docked
constexpr std::uint32_t kFocusStateInFocus = 1;
void operation_mode(GuestContext& c, GuestMemory&) { c.x[0] = kOperationModeConsole; }
void focus_state(GuestContext& c, GuestMemory&) { c.x[0] = kFocusStateInFocus; }

// void GetDisplayVersion(DisplayVersion* out): a 16-byte NUL-terminated string.
void display_version(GuestContext& c, GuestMemory& m) {
    if (m.contains(c.x[0], 16)) std::memcpy(m.host(c.x[0]), "5.4.1\0\0\0\0\0\0\0\0\0\0", 16);
}

// nn::settings::LanguageCode::Make(Language): the code for a Language enum value, packed into an 8-byte integer.
std::uint64_t pack(const char* s) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8 && s[i]; ++i) v |= static_cast<std::uint64_t>(static_cast<unsigned char>(s[i])) << (8 * i);
    return v;
}

// LanguageCode (8-byte string, returned by value in x0) from the user's selected game language (or Windows UI language when Auto).
void desired_language(GuestContext& c, GuestMemory&) {
    c.x[0] = pack(game_language_nvn_code(host_effective_language()));
}

void language_code_make(GuestContext& c, GuestMemory&) {
    static const char* const kCodes[] = {"ja", "en-US", "fr", "de", "it", "es", "zh-CN", "ko", "nl", "pt",
                                         "ru", "zh-TW", "en-GB", "fr-CA", "es-419", "zh-Hans", "zh-Hant"};
    const std::uint64_t lang = static_cast<std::uint32_t>(c.x[0]);
    c.x[0] = lang < std::size(kCodes) ? pack(kCodes[lang]) : 0;
}
// bool operator==(const LanguageCode&, const LanguageCode&)
void language_code_equal(GuestContext& c, GuestMemory& m) {
    c.x[0] = m.contains(c.x[0], 8) && m.contains(c.x[1], 8) && m.read<std::uint64_t>(c.x[0]) == m.read<std::uint64_t>(c.x[1]);
}

// void GetExpectedVolumeBalance(float* out_main, float* out_sub)
void volume_balance(GuestContext& c, GuestMemory& m) {
    for (int i = 0; i < 2; ++i)
        if (m.contains(c.x[i], 4)) m.write<float>(c.x[i], 1.0f);
}

}  // namespace

void register_nn_oe(HleTable& t) {
    for (const char* n : {"_ZN2nn2oe10InitializeEv", "_ZN2nn2oe17FinishStartupLogoEv",
                          "_ZN2nn2oe20SetFocusHandlingModeENS0_17FocusHandlingModeE", "_ZN2nn2oe21EndBlockingHomeButtonEv",
                          "_ZN2nn2oe23BeginBlockingHomeButtonEv", "_ZN2nn2oe24SetExpectedVolumeBalanceEff",
                          "_ZN2nn2oe27SetPerformanceConfigurationENS0_15PerformanceModeEi",
                          "_ZN2nn2oe28SetResumeNotificationEnabledEb", "_ZN2nn2oe31EnterExitRequestHandlingSectionEv",
                          "_ZN2nn2oe31LeaveExitRequestHandlingSectionEv",
                          "_ZN2nn2oe38SetUserInactivityDetectionTimeExtendedEb",
                          "_ZN2nn2oe42SetOperationModeChangedNotificationEnabledEb",
                          "_ZN2nn2oe44SetPerformanceModeChangedNotificationEnabledEb"})
        t.add(n, nop);
    t.add("_ZN2nn2oe16GetOperationModeEv", operation_mode);
    t.add("_ZN2nn2oe20GetCurrentFocusStateEv", focus_state);
    t.add("_ZN2nn2oe17GetDisplayVersionEPNS0_14DisplayVersionE", display_version);
    t.add("_ZN2nn2oe18GetDesiredLanguageEv", desired_language);
    t.add("_ZN2nn8settings12LanguageCode4MakeENS0_8LanguageE", language_code_make);
    t.add("_ZN2nn8settingseqERKNS0_12LanguageCodeES3_", language_code_equal);
    t.add("_ZN2nn2oe24GetExpectedVolumeBalanceEPfS1_", volume_balance);
    t.add("_ZN2nn2oe21TryPopLaunchParameterEPmPvm", ret_false);
    t.add("_ZN2nn2oe25TryPopNotificationMessageEPj", ret_false);
}

}  // namespace armsvr

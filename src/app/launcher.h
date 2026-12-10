#pragma once
// Modern Win32 startup launcher shown before initializing Vulkan/guest execution (skipped with --no-launcher).
#include <string>

#include "runtime/host_settings.h"

namespace armsvr {

enum class LauncherAction : std::uint8_t {
    Cancel = 0,
    LaunchDesktop = 1,
    LaunchVr = 2,
};

struct LauncherOptions {
    bool initial_vr = false;
    bool openxr_compiled = false;
    std::string openxr_runtime_name;
    std::string extracted_dir;
};

struct LauncherResult {
    LauncherAction action = LauncherAction::Cancel;
    HostSettings settings{};
};

LauncherResult run_launcher_dialog(const LauncherOptions& opts);

}  // namespace armsvr

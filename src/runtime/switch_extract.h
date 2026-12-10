#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace armsvr {

inline constexpr std::uint64_t kArmsBaseTitleId = 0x01009B500007C000ull;
inline constexpr std::uint64_t kArmsUpdateTitleId = 0x01009B500007C800ull;

struct ExtractResult {
    bool ok = false;
    std::string error;
    std::string wrong_input_id;  // optional RecompLauncher input id ("game", "update", "prod", "title")
};

struct DetectedNspPair {
    std::filesystem::path base_nsp;
    std::filesystem::path update_nsp;
    std::filesystem::path prod_keys;
    std::filesystem::path title_keys;
};

// Returns true if `dir` already contains extracted ARMS files (exefs/main or main.elf + romfs/).
bool has_extracted_game_files(const std::filesystem::path& dir);

// Resolves the main/sdk executable paths inside `extracted_dir/exefs` (prefers NSO0 `main`/`sdk`, falls back to `.elf`).
std::filesystem::path resolve_main_binary_path(const std::filesystem::path& extracted_dir);
std::filesystem::path resolve_sdk_binary_path(const std::filesystem::path& extracted_dir);

// Searches for prod.keys near `hint_dir`, current directory, or %USERPROFILE%\.switch\prod.keys.
std::filesystem::path find_prod_keys(const std::filesystem::path& hint_dir = {});

// Scans `dir` (and `nsp/` fallback when `dir` is default "extracted") for ARMS base + update NSPs.
std::optional<DetectedNspPair> detect_nsp_pair_in_dir(const std::filesystem::path& dir,
                                                      const std::filesystem::path& prod_keys_override = {},
                                                      const std::filesystem::path& title_keys_override = {});

// Extracts ARMS ExeFS (from update NCA) and patched BKTR RomFS (base + update NCAs) into `out_dir`.
// Writes `out_dir/.prepared_v1` atomically on success.
ExtractResult extract_arms_nsp(const std::filesystem::path& base_nsp,
                               const std::filesystem::path& update_nsp,
                               const std::filesystem::path& prod_keys,
                               const std::filesystem::path& title_keys,
                               const std::filesystem::path& out_dir,
                               const std::function<void(float, const std::string&)>& on_progress = {});

}  // namespace armsvr

#pragma once
#include <filesystem>
#include <optional>
#include <string>

namespace armsvr {

// Maps a guest path on the mounted RomFS ("<mount>:/dir/file") to a host path under romfs_dir.
// Rejects other mounts, absolute paths and any ".." component (guest data must not escape romfs_dir).
std::optional<std::filesystem::path> resolve_rom_path(const std::filesystem::path& romfs_dir,
                                                      const std::string& mount, const std::string& guest_path);

}  // namespace armsvr

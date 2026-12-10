#pragma once
// Loads main.elf (output of nx2elf) into guest memory the way the Switch loader would:
// maps PT_LOAD segments at kMainBase, applies R_AARCH64_RELATIVE, binds imports to HLE thunks.
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/hle.h"

namespace armsvr {

// Guest load address of main. The recompiler must assume the same base.
inline constexpr GuestAddr kMainBase = 0x0800'0000;
// Ghidra project ARMS_1214 uses image base 0x100000 for an ELF linked at 0:
// guest address = kMainBase + (ghidra address - kGhidraBias).
inline constexpr GuestAddr kGhidraBias = 0x10'0000;
constexpr GuestAddr from_ghidra(GuestAddr ghidra_addr) { return kMainBase + ghidra_addr - kGhidraBias; }

struct LoadedImage {
    GuestAddr base = 0, end = 0;
    std::size_t relative_relocs = 0;
    std::size_t symbol_relocs = 0;
    std::size_t imports_unimplemented = 0;  // distinct imported names without an HLE implementation
    std::unordered_map<std::string, GuestAddr> exports;  // defined dynamic symbols, e.g. nninitStartup, nnMain
    std::vector<GuestAddr> init_array;                    // static constructors, run before nnMain
};

// `sdk_elf` (optional) supplies the values of imported data objects (math tables, constants).
std::optional<LoadedImage> load_main_elf(const std::filesystem::path& path, GuestMemory& mem, HleTable& hle,
                                         std::string& error, const std::filesystem::path& sdk_elf = {});

}  // namespace armsvr

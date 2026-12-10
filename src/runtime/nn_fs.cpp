// nn::fs: the read-only RomFS (extracted/romfs, mount name given to MountRom) and one writable save-data
// mount (<extracted>/../save, created on demand) for the single local user. Every call runs under the
// module mutex set in register_nn_fs.
#include "runtime/nn_fs.h"
#include "runtime/host_settings.h"

#include <algorithm>
#include <io.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "runtime/hle.h"

namespace armsvr {
namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kResultSuccess = 0;
constexpr std::uint64_t kResultPathNotFound = 0x202;       // nn::Result(module 2 = fs, description 1)
constexpr std::uint64_t kResultPathAlreadyExists = 0x402;  // description 2
constexpr std::uint64_t kResultWriteDenied = 0x1002;       // shortcut: description 8, guessed "not permitted" (RomFS is read-only)
constexpr std::uint32_t kModeWrite = 2;  // nn::fs::OpenMode_Write (Read = 1, AllowAppend = 4)

struct FileCloser { void operator()(std::FILE* f) const { if (f) std::fclose(f); } };
struct Mount { fs::path root; bool writable; };
struct DirListing { std::vector<std::pair<std::string, std::int64_t>> entries; std::size_t next = 0; };  // size -1 = directory

struct FsState {
    fs::path romfs_dir, save_dir;
    std::map<std::string, Mount> mounts;  // by guest mount name
    std::vector<std::unique_ptr<std::FILE, FileCloser>> files;  // FileHandle = index + 1
    std::vector<std::unique_ptr<DirListing>> dirs;              // DirectoryHandle = index + 1
} g_fs;

std::FILE* file_from_handle(std::uint64_t h) {
    return h >= 1 && h <= g_fs.files.size() ? g_fs.files[h - 1].get() : nullptr;
}

// "<mount>:/a/b" -> host path inside that mount's root; nullopt for unknown mounts, absolute paths and "..".
std::optional<fs::path> resolve(const std::string& guest_path, bool* writable = nullptr) {
    const auto colon = guest_path.find(":/");
    if (colon == std::string::npos) return std::nullopt;
    auto it = g_fs.mounts.find(guest_path.substr(0, colon));
    if (it == g_fs.mounts.end()) return std::nullopt;
    if (writable) *writable = it->second.writable;
    auto p = resolve_rom_path(it->second.root, it->first, guest_path);
    if (!p && guest_path.size() == colon + 2) return it->second.root;  // the mount root itself
    return p;
}

void query_mount_rom_cache_size(GuestContext& c, GuestMemory& m) {  // (size_t* out)
    if (m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], 0x1000);
    c.x[0] = kResultSuccess;
}

void mount_rom(GuestContext& c, GuestMemory& m) {  // (const char* name, void* cache, size_t cache_size)
    g_fs.mounts[m.read_cstr(c.x[0], 32)] = {g_fs.romfs_dir, false};
    c.x[0] = kResultSuccess;
}
void mount_save_data(GuestContext& c, GuestMemory& m) {  // (const char* name, const Uid&)
    std::error_code ec;
    fs::create_directories(g_fs.save_dir, ec);
    g_fs.mounts[m.read_cstr(c.x[0], 32)] = {g_fs.save_dir, true};
    c.x[0] = ec ? kResultPathNotFound : kResultSuccess;
}
void unmount(GuestContext& c, GuestMemory& m) { g_fs.mounts.erase(m.read_cstr(c.x[0], 32)); }  // (const char* name)
void ensure_save_data(GuestContext& c, GuestMemory&) {  // Result (const Uid&)
    std::error_code ec;
    fs::create_directories(g_fs.save_dir, ec);
    c.x[0] = ec ? kResultPathNotFound : kResultSuccess;
}
void is_save_data_existing(GuestContext& c, GuestMemory&) { c.x[0] = fs::is_directory(g_fs.save_dir); }  // bool (ApplicationId, const Uid&)
void commit_save_data(GuestContext& c, GuestMemory&) { c.x[0] = kResultSuccess; }  // files are written through immediately

void open_file(GuestContext& c, GuestMemory& m) {  // (FileHandle* out, const char* path, int mode)
    const std::uint32_t mode = static_cast<std::uint32_t>(c.x[2]);
    bool writable = false;
    const std::string path = m.read_cstr(c.x[1]);
    static const bool trace = std::getenv("ARMSVR_TRACE_FS") != nullptr;
    if (trace) log("nn::fs::OpenFile '%s' mode %u", path.c_str(), mode);
    auto host = resolve(path, &writable);
    const bool want_write = (mode & kModeWrite) != 0;
    if (!host || !m.contains(c.x[0], 8)) {
        log("nn::fs::OpenFile: '%s' is not on a known mount", path.c_str());
        return void(c.x[0] = kResultPathNotFound);
    }
    if (want_write && !writable) return void(c.x[0] = kResultWriteDenied);
    std::FILE* f = _wfopen(host->c_str(), want_write ? L"r+b" : L"rb");  // a file must exist (CreateFile first)
    if (!f) {
        log("nn::fs::OpenFile: cannot open '%s'", path.c_str());
        return void(c.x[0] = kResultPathNotFound);
    }
    g_fs.files.emplace_back(f);
    m.write<std::uint64_t>(c.x[0], g_fs.files.size());
    c.x[0] = kResultSuccess;
}

void read_file(GuestContext& c, GuestMemory& m) {  // (size_t* out_read, FileHandle, int64 offset, void* buf, size_t size[, ReadOption])
    std::FILE* f = file_from_handle(c.x[1]);
    const std::uint64_t buf = c.x[3], size = c.x[4];
    if (!f || !m.contains(buf, size) || _fseeki64(f, static_cast<std::int64_t>(c.x[2]), SEEK_SET) != 0) {
        c.x[0] = kResultPathNotFound;
        return;
    }
    std::size_t got = std::fread(m.host(buf), 1, size, f);
    if (c.x[0] && m.contains(c.x[0], 8)) m.write<std::uint64_t>(c.x[0], got);
    c.x[0] = kResultSuccess;
}

void write_file(GuestContext& c, GuestMemory& m) {  // (FileHandle, int64 offset, const void* buf, size_t size, const WriteOption&)
    std::FILE* f = file_from_handle(c.x[0]);
    const std::uint64_t buf = c.x[2], size = c.x[3];
    if (!f || !m.contains(buf, size) || _fseeki64(f, static_cast<std::int64_t>(c.x[1]), SEEK_SET) != 0)
        return void(c.x[0] = kResultPathNotFound);
    const bool ok = std::fwrite(m.host(buf), 1, size, f) == size;
    if (ok && (c.x[4] && m.contains(c.x[4], 4) && (m.read<std::uint32_t>(c.x[4]) & 1))) std::fflush(f);  // WriteOption::Flush
    c.x[0] = ok ? kResultSuccess : kResultWriteDenied;
}
void flush_file(GuestContext& c, GuestMemory&) {  // (FileHandle)
    if (std::FILE* f = file_from_handle(c.x[0])) std::fflush(f);
    c.x[0] = kResultSuccess;
}
void set_file_size(GuestContext& c, GuestMemory&) {  // (FileHandle, int64 size)
    std::FILE* f = file_from_handle(c.x[0]);
    if (!f) return void(c.x[0] = kResultPathNotFound);
    std::fflush(f);
    c.x[0] = _chsize_s(_fileno(f), static_cast<std::int64_t>(c.x[1])) == 0 ? kResultSuccess : kResultWriteDenied;
}

void get_file_size(GuestContext& c, GuestMemory& m) {  // (int64* out, FileHandle)
    std::FILE* f = file_from_handle(c.x[1]);
    if (!f || !m.contains(c.x[0], 8) || _fseeki64(f, 0, SEEK_END) != 0) {
        c.x[0] = kResultPathNotFound;
        return;
    }
    m.write<std::int64_t>(c.x[0], _ftelli64(f));
    c.x[0] = kResultSuccess;
}

void close_file(GuestContext& c, GuestMemory&) {  // (FileHandle)
    if (file_from_handle(c.x[0])) g_fs.files[c.x[0] - 1].reset();
}

// CreateFile(path, int64 size): zero-filled; fails if it exists. Directories are made on demand, like the SDK would require beforehand.
void create_file(GuestContext& c, GuestMemory& m) {
    bool writable = false;
    auto host = resolve(m.read_cstr(c.x[0]), &writable);
    if (!host) return void(c.x[0] = kResultPathNotFound);
    if (!writable) return void(c.x[0] = kResultWriteDenied);
    std::error_code ec;
    if (fs::exists(*host, ec)) return void(c.x[0] = kResultPathAlreadyExists);
    std::FILE* f = _wfopen(host->c_str(), L"wb");
    if (!f) return void(c.x[0] = kResultPathNotFound);
    const bool ok = _chsize_s(_fileno(f), static_cast<std::int64_t>(c.x[1])) == 0;
    std::fclose(f);
    c.x[0] = ok ? kResultSuccess : kResultWriteDenied;
}
void delete_file(GuestContext& c, GuestMemory& m) {  // (path)
    bool writable = false;
    auto host = resolve(m.read_cstr(c.x[0]), &writable);
    if (!host) return void(c.x[0] = kResultPathNotFound);
    if (!writable) return void(c.x[0] = kResultWriteDenied);
    std::error_code ec;
    c.x[0] = fs::remove(*host, ec) ? kResultSuccess : kResultPathNotFound;
}
void create_directory(GuestContext& c, GuestMemory& m) {  // (path)
    bool writable = false;
    auto host = resolve(m.read_cstr(c.x[0]), &writable);
    if (!host) return void(c.x[0] = kResultPathNotFound);
    if (!writable) return void(c.x[0] = kResultWriteDenied);
    std::error_code ec;
    if (fs::exists(*host, ec)) return void(c.x[0] = kResultPathAlreadyExists);
    c.x[0] = fs::create_directories(*host, ec) ? kResultSuccess : kResultPathNotFound;
}
void get_entry_type(GuestContext& c, GuestMemory& m) {  // (DirectoryEntryType* out: 0 directory, 1 file, const char* path)
    auto host = resolve(m.read_cstr(c.x[1]));
    std::error_code ec;
    if (!host || !m.contains(c.x[0], 4) || !fs::exists(*host, ec)) return void(c.x[0] = kResultPathNotFound);
    m.write<std::int32_t>(c.x[0], fs::is_directory(*host, ec) ? 0 : 1);
    c.x[0] = kResultSuccess;
}

void open_directory(GuestContext& c, GuestMemory& m) {  // (DirectoryHandle* out, const char* path, int mode: 1 dirs, 2 files)
    auto host = resolve(m.read_cstr(c.x[1]));
    std::error_code ec;
    if (!host || !m.contains(c.x[0], 8) || !fs::is_directory(*host, ec)) return void(c.x[0] = kResultPathNotFound);
    auto d = std::make_unique<DirListing>();
    const std::uint32_t mode = static_cast<std::uint32_t>(c.x[2]);
    for (const auto& e : fs::directory_iterator(*host, ec)) {
        const bool dir = e.is_directory(ec);
        if ((dir && !(mode & 1)) || (!dir && !(mode & 2))) continue;
        d->entries.emplace_back(e.path().filename().string(), dir ? -1 : static_cast<std::int64_t>(e.file_size(ec)));
    }
    // RomFS lists entries in byte order of the names (uppercase before lowercase); the host's order is its own.
    std::sort(d->entries.begin(), d->entries.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    g_fs.dirs.push_back(std::move(d));
    m.write<std::uint64_t>(c.x[0], g_fs.dirs.size());
    c.x[0] = kResultSuccess;
}
// ReadDirectory(int64* out_count, DirectoryEntry* entries, DirectoryHandle, int64 max)
// DirectoryEntry (0x310 bytes): char name[0x301] @0, int8 type @0x304 (0 dir, 1 file), int64 file size @0x308.
void read_directory(GuestContext& c, GuestMemory& m) {
    const std::uint64_t h = c.x[2];
    const std::int64_t max = static_cast<std::int64_t>(c.x[3]);
    if (h < 1 || h > g_fs.dirs.size() || !g_fs.dirs[h - 1] || max < 0 || !m.contains(c.x[1], static_cast<std::uint64_t>(max) * 0x310))
        return void(c.x[0] = kResultPathNotFound);
    DirListing& d = *g_fs.dirs[h - 1];
    std::int64_t n = 0;
    for (; n < max && d.next < d.entries.size(); ++n, ++d.next) {
        const auto& [name, size] = d.entries[d.next];
        std::uint8_t* e = m.host(c.x[1] + n * 0x310);
        std::memset(e, 0, 0x310);
        std::memcpy(e, name.c_str(), std::min<std::size_t>(name.size(), 0x300));
        e[0x304] = size < 0 ? 0 : 1;
        const std::int64_t fsize = size < 0 ? 0 : size;
        std::memcpy(e + 0x308, &fsize, 8);
    }
    if (m.contains(c.x[0], 8)) m.write<std::int64_t>(c.x[0], n);
    c.x[0] = kResultSuccess;
}
void close_directory(GuestContext& c, GuestMemory&) {  // (DirectoryHandle)
    if (c.x[0] >= 1 && c.x[0] <= g_fs.dirs.size()) g_fs.dirs[c.x[0] - 1].reset();
}

}  // namespace

std::optional<fs::path> resolve_rom_path(const fs::path& romfs_dir, const std::string& mount, const std::string& guest_path) {
    const std::string prefix = mount + ":/";
    if (mount.empty() || guest_path.compare(0, prefix.size(), prefix) != 0) return std::nullopt;
    std::size_t first = prefix.size();
    while (first < guest_path.size() && (guest_path[first] == '/' || guest_path[first] == '\\')) ++first;  // "content://x" == "content:/x"
    fs::path rel = fs::path(guest_path.substr(first)).lexically_normal();
    if (rel.empty() || rel.is_absolute() || rel.has_root_name() || rel.has_root_directory()) return std::nullopt;
    for (const auto& part : rel)
        if (part == "..") return std::nullopt;
    return romfs_dir / rel;
}

void register_nn_fs(HleTable& t, const std::string& romfs_dir) {
    static std::mutex lock;  // host state shared by all guest threads
    t.serialize = &lock;
    g_fs.romfs_dir = romfs_dir;
    const fs::path data_dir = host_data_dir();
    g_fs.save_dir = data_dir.empty() ? (fs::path(romfs_dir).parent_path() / "save") : (data_dir / "save");
    t.add("_ZN2nn2fs22QueryMountRomCacheSizeEPm", query_mount_rom_cache_size);
    t.add("_ZN2nn2fs8MountRomEPKcPvm", mount_rom);
    t.add("_ZN2nn2fs13MountSaveDataEPKcRKNS_7account3UidE", mount_save_data);
    t.add("_ZN2nn2fs7UnmountEPKc", unmount);
    t.add("_ZN2nn2fs14EnsureSaveDataERKNS_7account3UidE", ensure_save_data);
    t.add("_ZN2nn2fs18IsSaveDataExistingENS_13ApplicationIdERKNS_7account3UidE", is_save_data_existing);
    t.add("_ZN2nn2fs14CommitSaveDataEPKc", commit_save_data);
    t.add("_ZN2nn2fs8OpenFileEPNS0_10FileHandleEPKci", open_file);
    t.add("_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvm", read_file);
    t.add("_ZN2nn2fs8ReadFileEPmNS0_10FileHandleElPvmRKNS0_10ReadOptionE", read_file);
    t.add("_ZN2nn2fs9WriteFileENS0_10FileHandleElPKvmRKNS0_11WriteOptionE", write_file);
    t.add("_ZN2nn2fs9FlushFileENS0_10FileHandleE", flush_file);
    t.add("_ZN2nn2fs11SetFileSizeENS0_10FileHandleEl", set_file_size);
    t.add("_ZN2nn2fs11GetFileSizeEPlNS0_10FileHandleE", get_file_size);
    t.add("_ZN2nn2fs9CloseFileENS0_10FileHandleE", close_file);
    t.add("_ZN2nn2fs10CreateFileEPKcl", create_file);
    t.add("_ZN2nn2fs10DeleteFileEPKc", delete_file);
    t.add("_ZN2nn2fs15CreateDirectoryEPKc", create_directory);
    t.add("_ZN2nn2fs12GetEntryTypeEPNS0_18DirectoryEntryTypeEPKc", get_entry_type);
    t.add("_ZN2nn2fs13OpenDirectoryEPNS0_15DirectoryHandleEPKci", open_directory);
    t.add("_ZN2nn2fs13ReadDirectoryEPlPNS0_14DirectoryEntryENS0_15DirectoryHandleEl", read_directory);
    t.add("_ZN2nn2fs14CloseDirectoryENS0_15DirectoryHandleE", close_directory);
    t.serialize = nullptr;
}

}  // namespace armsvr

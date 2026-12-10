#include "runtime/loader.h"

#include <fstream>
#include <iterator>
#include <set>
#include <unordered_map>
#include <vector>

namespace armsvr {
namespace {

constexpr std::uint32_t PT_LOAD = 1, SHT_RELA = 4, SHT_DYNAMIC = 6, SHT_DYNSYM = 11;
constexpr std::int64_t DT_INIT_ARRAY = 25, DT_INIT_ARRAYSZ = 27;
constexpr std::uint32_t R_ABS64 = 257, R_GLOB_DAT = 1025, R_JUMP_SLOT = 1026, R_RELATIVE = 1027;

template <class T> bool get(const std::vector<std::uint8_t>& f, std::uint64_t off, T& out) {
    if (off > f.size() || sizeof(T) > f.size() - off) return false;
    std::memcpy(&out, f.data() + off, sizeof(T));
    return true;
}

// Imported data symbols (STT_OBJECT): the symbol address must hold the object itself.
// Values come from the real SDK image (sdk.elf: nn::util math tables, constants, C++ ABI objects);
// pointers stored inside copied objects are not relocated (shortcut: the constants and tables main imports
// hold none; the __cxxabiv1 vtables are only compared by address).
// stdin/stdout/stderr are `FILE*` variables: each cell points at an opaque 256-byte FILE object of its own,
// so fprintf(stderr, ...) can tell the streams apart once it is implemented.
class DataImports {
public:
    DataImports(GuestMemory& mem, const std::filesystem::path& sdk_elf) : mem_(mem) { index_sdk(sdk_elf); }

    std::optional<GuestAddr> resolve(const std::string& name, bool is_object) {
        if (!is_object) return std::nullopt;
        if (auto it = cache_.find(name); it != cache_.end()) return it->second;
        mem_.commit(kBase, kSize);
        static const char* const kStreams[] = {"stdin", "stdout", "stderr"};
        for (int i = 0; i < 3; ++i) {
            if (name != kStreams[i]) continue;
            const GuestAddr cell = kBase + 16 * i;
            mem_.write<std::uint64_t>(cell, kBase + 0x100 * (i + 1));
            return cache_[name] = cell;
        }
        std::uint64_t size = 64;  // not in the SDK image: a zeroed blob keeps its address usable
        const std::uint8_t* src = nullptr;
        if (auto it = objects_.find(name); it != objects_.end()) src = sdk_.data() + it->second.first, size = it->second.second;
        next_ = (next_ + 15) & ~15ull;
        if (next_ + size > kBase + kSize) throw GuestStop{"data import area exhausted", 0};
        if (src) std::memcpy(mem_.host(next_), src, size);
        const GuestAddr at = next_;
        next_ += size;
        return cache_[name] = at;
    }

private:
    static constexpr GuestAddr kBase = 0xC'2000'0000;
    static constexpr std::uint64_t kSize = 0x40000;

    void index_sdk(const std::filesystem::path& path) {
        if (path.empty()) return;
        std::ifstream in(path, std::ios::binary);
        if (!in) return;
        sdk_.assign(std::istreambuf_iterator<char>(in), {});
        std::uint64_t phoff, shoff;
        std::uint16_t phnum, shentsize, shnum;
        if (sdk_.size() < 64 || !get(sdk_, 0x20, phoff) || !get(sdk_, 0x28, shoff) || !get(sdk_, 0x38, phnum) ||
            !get(sdk_, 0x3A, shentsize) || !get(sdk_, 0x3C, shnum))
            return;
        struct Seg { std::uint64_t vaddr, off, filesz; };
        std::vector<Seg> segs;
        for (std::uint16_t i = 0; i < phnum; ++i) {
            std::uint32_t type;
            Seg s;
            const std::uint64_t o = phoff + i * 56ull;
            if (get(sdk_, o, type) && type == PT_LOAD && get(sdk_, o + 8, s.off) && get(sdk_, o + 16, s.vaddr) &&
                get(sdk_, o + 32, s.filesz))
                segs.push_back(s);
        }
        for (std::uint16_t i = 0; i < shnum; ++i) {
            const std::uint64_t h = shoff + i * std::uint64_t(shentsize);
            std::uint32_t type, link;
            std::uint64_t off, size;
            if (!get(sdk_, h + 4, type) || type != SHT_DYNSYM || !get(sdk_, h + 24, off) || !get(sdk_, h + 32, size) ||
                !get(sdk_, h + 40, link))
                continue;
            std::uint64_t stroff;
            if (!get(sdk_, shoff + link * std::uint64_t(shentsize) + 24, stroff)) continue;
            for (std::uint64_t so = off; so + 24 <= off + size; so += 24) {
                std::uint32_t name_off;
                std::uint8_t info;
                std::uint16_t shndx;
                std::uint64_t value, sz;
                if (!get(sdk_, so, name_off) || !get(sdk_, so + 4, info) || !get(sdk_, so + 6, shndx) ||
                    !get(sdk_, so + 8, value) || !get(sdk_, so + 16, sz))
                    continue;
                if (shndx == 0 || (info & 0xF) != 1 || sz == 0 || stroff + name_off >= sdk_.size()) continue;
                for (const Seg& s : segs)  // objects in .bss have no file bytes and stay unindexed (zero blob)
                    if (value >= s.vaddr && value + sz <= s.vaddr + s.filesz && s.off + (value - s.vaddr) + sz <= sdk_.size()) {
                        const char* p = reinterpret_cast<const char*>(sdk_.data() + stroff + name_off);
                        objects_.emplace(std::string(p, strnlen(p, sdk_.size() - (stroff + name_off))),
                                         std::make_pair(s.off + (value - s.vaddr), sz));
                        break;
                    }
            }
        }
    }

    GuestMemory& mem_;
    std::vector<std::uint8_t> sdk_;
    std::unordered_map<std::string, std::pair<std::uint64_t, std::uint64_t>> objects_;  // name -> (file offset, size)
    std::unordered_map<std::string, GuestAddr> cache_;
    GuestAddr next_ = kBase + 0x1000;
};

}  // namespace

std::optional<LoadedImage> load_main_elf(const std::filesystem::path& path, GuestMemory& mem, HleTable& hle,
                                         std::string& error, const std::filesystem::path& sdk_elf) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return error = "cannot open " + path.string(), std::nullopt;
    std::vector<std::uint8_t> f((std::istreambuf_iterator<char>(in)), {});
    if (f.size() < 64 || std::memcmp(f.data(), "\x7f" "ELF\x02\x01", 6) != 0)
        return error = "not an ELF64 little-endian file", std::nullopt;

    std::uint64_t phoff, shoff;
    std::uint16_t phnum, shentsize, shnum;
    get(f, 0x20, phoff), get(f, 0x28, shoff), get(f, 0x38, phnum), get(f, 0x3A, shentsize), get(f, 0x3C, shnum);

    DataImports data(mem, sdk_elf);
    LoadedImage img;
    img.base = img.end = kMainBase;
    for (std::uint16_t i = 0; i < phnum; ++i) {
        std::uint64_t o = phoff + i * 56ull, off, vaddr, filesz, memsz;
        std::uint32_t type;
        if (!get(f, o, type) || !get(f, o + 8, off) || !get(f, o + 16, vaddr) || !get(f, o + 32, filesz) ||
            !get(f, o + 40, memsz))
            return error = "truncated program header", std::nullopt;
        if (type != PT_LOAD) continue;
        if (filesz > memsz || off > f.size() || filesz > f.size() - off)
            return error = "segment outside the file", std::nullopt;
        GuestAddr page = (kMainBase + vaddr) & ~0xFFFull;
        if (!mem.commit(page, kMainBase + vaddr + memsz - page)) return error = "cannot commit segment", std::nullopt;
        std::memcpy(mem.host(kMainBase + vaddr), f.data() + off, filesz);  // .bss stays zero (fresh commit)
        img.end = std::max(img.end, kMainBase + vaddr + memsz);
    }

    struct Sec { std::uint32_t type, link; std::uint64_t off, size; };
    std::vector<Sec> secs(shnum);
    for (std::uint16_t i = 0; i < shnum; ++i) {
        std::uint64_t o = shoff + i * std::uint64_t(shentsize);
        if (!get(f, o + 4, secs[i].type) || !get(f, o + 24, secs[i].off) || !get(f, o + 32, secs[i].size) ||
            !get(f, o + 40, secs[i].link))
            return error = "truncated section header", std::nullopt;
    }

    auto sym_name = [&](const Sec& strtab, std::uint32_t name_off) {
        if (strtab.off + name_off >= f.size()) return std::string();
        const char* p = reinterpret_cast<const char*>(f.data() + strtab.off + name_off);
        return std::string(p, strnlen(p, f.size() - (strtab.off + name_off)));
    };
    for (const Sec& dynsym : secs) {
        if (dynsym.type != SHT_DYNSYM || dynsym.link >= secs.size()) continue;
        for (std::uint64_t so = dynsym.off; so + 24 <= dynsym.off + dynsym.size; so += 24) {
            std::uint32_t name_off;
            std::uint16_t shndx;
            std::uint64_t value;
            get(f, so, name_off), get(f, so + 6, shndx), get(f, so + 8, value);
            if (shndx != 0 && name_off != 0) img.exports[sym_name(secs[dynsym.link], name_off)] = kMainBase + value;
        }
    }

    std::set<std::string> unimplemented;
    for (const Sec& rela : secs) {
        if (rela.type != SHT_RELA || rela.link >= secs.size() || secs[rela.link].type != SHT_DYNSYM) continue;
        const Sec& dynsym = secs[rela.link];
        const Sec& strtab = secs[dynsym.link];
        for (std::uint64_t o = rela.off; o + 24 <= rela.off + rela.size; o += 24) {
            std::uint64_t r_off, r_info;
            std::int64_t addend;
            get(f, o, r_off), get(f, o + 8, r_info), get(f, o + 16, addend);
            std::uint32_t type = static_cast<std::uint32_t>(r_info), sym = static_cast<std::uint32_t>(r_info >> 32);
            GuestAddr where = kMainBase + r_off;
            if (where < kMainBase || where + 8 > img.end) return error = "relocation outside the image", std::nullopt;

            if (type == R_RELATIVE) {
                mem.write<std::uint64_t>(where, kMainBase + addend);
                ++img.relative_relocs;
                continue;
            }
            if (type != R_ABS64 && type != R_GLOB_DAT && type != R_JUMP_SLOT) continue;  // other types: none seen

            std::uint64_t so = dynsym.off + sym * 24ull, value;
            std::uint32_t name_off;
            std::uint16_t shndx;
            if (!get(f, so, name_off) || !get(f, so + 6, shndx) || !get(f, so + 8, value) ||
                strtab.off + name_off >= f.size())
                return error = "bad dynamic symbol", std::nullopt;
            GuestAddr target;
            if (shndx != 0) {
                target = kMainBase + value;  // defined inside main
            } else {
                std::string name = sym_name(strtab, name_off);
                std::uint8_t sym_info = 0;
                get(f, so + 4, sym_info);
                if (auto d = data.resolve(name, (sym_info & 0xF) == 1)) {
                    target = *d;
                } else {
                    target = hle.resolve(name);
                    if (!hle.implemented(target)) unimplemented.insert(name);
                }
            }
            mem.write<std::uint64_t>(where, target + addend);
            ++img.symbol_relocs;
        }
    }
    img.imports_unimplemented = unimplemented.size();

    // .init_array: DT_INIT_ARRAY / DT_INIT_ARRAYSZ from .dynamic; the slots were just relocated.
    for (const Sec& dyn : secs) {
        if (dyn.type != SHT_DYNAMIC) continue;
        std::uint64_t arr = 0, arr_size = 0;
        for (std::uint64_t o = dyn.off; o + 16 <= dyn.off + dyn.size; o += 16) {
            std::int64_t tag;
            std::uint64_t val;
            get(f, o, tag), get(f, o + 8, val);
            if (tag == DT_INIT_ARRAY) arr = val;
            if (tag == DT_INIT_ARRAYSZ) arr_size = val;
        }
        if (arr_size % 8 || kMainBase + arr + arr_size > img.end) return error = "bad .init_array", std::nullopt;
        for (std::uint64_t i = 0; i < arr_size; i += 8) img.init_array.push_back(mem.read<std::uint64_t>(kMainBase + arr + i));
    }
    return img;
}

}  // namespace armsvr

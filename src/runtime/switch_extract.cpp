#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "runtime/switch_extract.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <windows.h>
#include <bcrypt.h>

namespace armsvr {
namespace {

using Key16 = std::array<std::uint8_t, 16>;
using Key32 = std::array<std::uint8_t, 32>;

constexpr std::uint64_t kBktrNodeSize = 0x4000;

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

bool parse_hex(std::string_view hex, std::uint8_t* out, std::size_t expected_bytes) {
    std::string clean = trim(hex);
    if (clean.size() != expected_bytes * 2) return false;
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (std::size_t i = 0; i < expected_bytes; ++i) {
        int hi = nibble(clean[i * 2]);
        int lo = nibble(clean[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return true;
}

std::string to_hex(const std::uint8_t* data, std::size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(len * 2, '0');
    for (std::size_t i = 0; i < len; ++i) {
        s[i * 2] = kHex[data[i] >> 4];
        s[i * 2 + 1] = kHex[data[i] & 0xF];
    }
    return s;
}

std::uint32_t rd32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

std::uint64_t rd64(const std::uint8_t* p) {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

std::int32_t rdi32(const std::uint8_t* p) {
    std::int32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

std::int64_t rdi64(const std::uint8_t* p) {
    std::int64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// ---------------------------------------------------------------------------
// Hardware-accelerated AES-128-ECB / XTS / CTR via Windows CNG (bcrypt.dll)
// ---------------------------------------------------------------------------
class Aes128Ecb {
public:
    Aes128Ecb() = default;
    ~Aes128Ecb() { reset(); }
    Aes128Ecb(const Aes128Ecb&) = delete;
    Aes128Ecb& operator=(const Aes128Ecb&) = delete;

    bool init(const Key16& key) {
        reset();
        if (BCryptOpenAlgorithmProvider(&alg_, BCRYPT_AES_ALGORITHM, nullptr, 0) != 0) return false;
        wchar_t mode[] = BCRYPT_CHAIN_MODE_ECB;
        if (BCryptSetProperty(alg_, BCRYPT_CHAINING_MODE, reinterpret_cast<PUCHAR>(mode), sizeof(mode), 0) != 0) {
            reset();
            return false;
        }
        Key16 kcopy = key;
        if (BCryptGenerateSymmetricKey(alg_, &key_, nullptr, 0, kcopy.data(), static_cast<ULONG>(kcopy.size()), 0) != 0) {
            reset();
            return false;
        }
        return true;
    }

    bool encrypt_blocks(const std::uint8_t* in, std::uint8_t* out, std::size_t bytes) const {
        if (!key_ || (bytes % 16) != 0) return false;
        if (bytes == 0) return true;
        ULONG done = 0;
        return BCryptEncrypt(key_, const_cast<PUCHAR>(in), static_cast<ULONG>(bytes), nullptr, nullptr, 0, out,
                             static_cast<ULONG>(bytes), &done, 0) == 0 &&
               done == bytes;
    }

    bool decrypt_blocks(const std::uint8_t* in, std::uint8_t* out, std::size_t bytes) const {
        if (!key_ || (bytes % 16) != 0) return false;
        if (bytes == 0) return true;
        ULONG done = 0;
        return BCryptDecrypt(key_, const_cast<PUCHAR>(in), static_cast<ULONG>(bytes), nullptr, nullptr, 0, out,
                             static_cast<ULONG>(bytes), &done, 0) == 0 &&
               done == bytes;
    }

    void reset() {
        if (key_) {
            BCryptDestroyKey(key_);
            key_ = nullptr;
        }
        if (alg_) {
            BCryptCloseAlgorithmProvider(alg_, 0);
            alg_ = nullptr;
        }
    }

private:
    BCRYPT_ALG_HANDLE alg_ = nullptr;
    BCRYPT_KEY_HANDLE key_ = nullptr;
};

bool xts_decrypt_sectors(const Key32& key32, const std::uint8_t* src, std::uint8_t* dst, std::size_t bytes,
                         std::uint64_t sector0 = 0, std::size_t sector_size = 0x200) {
    if ((bytes % sector_size) != 0 || (sector_size % 16) != 0) return false;
    Key16 k1{}, k2{};
    std::memcpy(k1.data(), key32.data(), 16);
    std::memcpy(k2.data(), key32.data() + 16, 16);
    Aes128Ecb aes1, aes2;
    if (!aes1.init(k1) || !aes2.init(k2)) return false;

    const std::size_t n_sectors = bytes / sector_size;
    for (std::size_t s = 0; s < n_sectors; ++s) {
        std::uint8_t iv[16]{};
        std::uint64_t sec = sector0 + s;
        for (int i = 0; i < 8; ++i) iv[15 - i] = static_cast<std::uint8_t>((sec >> (i * 8)) & 0xFF);
        std::uint8_t tweak[16]{};
        if (!aes2.encrypt_blocks(iv, tweak, 16)) return false;

        for (std::size_t b = 0; b < sector_size / 16; ++b) {
            const std::uint8_t* in_blk = src + s * sector_size + b * 16;
            std::uint8_t* out_blk = dst + s * sector_size + b * 16;
            std::uint8_t tmp[16];
            for (int i = 0; i < 16; ++i) tmp[i] = in_blk[i] ^ tweak[i];
            if (!aes1.decrypt_blocks(tmp, out_blk, 16)) return false;
            for (int i = 0; i < 16; ++i) out_blk[i] ^= tweak[i];

            // Multiply tweak by x in GF(2^128) (little-endian)
            std::uint8_t carry = 0;
            for (int i = 0; i < 16; ++i) {
                std::uint8_t next_carry = static_cast<std::uint8_t>(tweak[i] >> 7);
                tweak[i] = static_cast<std::uint8_t>((tweak[i] << 1) | carry);
                carry = next_carry;
            }
            if (carry) tweak[0] ^= 0x87;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Keyset (prod.keys + optional title.keys)
// ---------------------------------------------------------------------------
struct KeySet {
    Key32 header_key{};
    bool has_header_key = false;
    std::array<Key16, 32> master_key{};
    std::array<bool, 32> has_master_key{};
    std::array<Key16, 32> titlekek{};
    std::array<bool, 32> has_titlekek{};
    std::array<Key16, 32> key_area_app{};
    std::array<bool, 32> has_key_area_app{};
    Key16 titlekek_source{};
    bool has_titlekek_source = false;
    Key16 key_area_app_source{};
    bool has_key_area_app_source = false;
    Key16 aes_kek_gen_source{};
    bool has_aes_kek_gen_source = false;
    Key16 aes_key_gen_source{};
    bool has_aes_key_gen_source = false;
    std::unordered_map<std::string, Key16> title_keys;  // lower-case 32-hex rights_id -> key

    bool load_prod_keys(const std::filesystem::path& path, std::string& err) {
        std::ifstream in(path);
        if (!in) return err = "Cannot open prod.keys: " + path.string(), false;
        std::string line;
        while (std::getline(in, line)) {
            if (auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string k = to_lower(trim(std::string_view(line).substr(0, eq)));
            std::string v = trim(std::string_view(line).substr(eq + 1));
            if (k == "header_key") {
                has_header_key = parse_hex(v, header_key.data(), 32);
            } else if (k == "titlekek_source") {
                has_titlekek_source = parse_hex(v, titlekek_source.data(), 16);
            } else if (k == "key_area_key_application_source") {
                has_key_area_app_source = parse_hex(v, key_area_app_source.data(), 16);
            } else if (k == "aes_kek_generation_source") {
                has_aes_kek_gen_source = parse_hex(v, aes_kek_gen_source.data(), 16);
            } else if (k == "aes_key_generation_source") {
                has_aes_key_gen_source = parse_hex(v, aes_key_gen_source.data(), 16);
            } else if (k.starts_with("master_key_") && k.size() == 13) {
                int idx = std::strtol(k.c_str() + 11, nullptr, 16);
                if (idx >= 0 && idx < 32) has_master_key[idx] = parse_hex(v, master_key[idx].data(), 16);
            } else if (k.starts_with("titlekek_") && k.size() == 11) {
                int idx = std::strtol(k.c_str() + 9, nullptr, 16);
                if (idx >= 0 && idx < 32) has_titlekek[idx] = parse_hex(v, titlekek[idx].data(), 16);
            } else if (k.starts_with("key_area_key_application_") && k.size() == 27) {
                int idx = std::strtol(k.c_str() + 25, nullptr, 16);
                if (idx >= 0 && idx < 32) has_key_area_app[idx] = parse_hex(v, key_area_app[idx].data(), 16);
            }
        }
        if (!has_header_key) return err = "prod.keys is missing header_key", false;
        // Derive titlekek_XX and key_area_key_application_XX from master_key_XX where not explicitly listed.
        for (int i = 0; i < 32; ++i) {
            if (!has_master_key[i]) continue;
            Aes128Ecb mk;
            if (!mk.init(master_key[i])) continue;
            if (!has_titlekek[i] && has_titlekek_source) {
                if (mk.decrypt_blocks(titlekek_source.data(), titlekek[i].data(), 16)) has_titlekek[i] = true;
            }
            if (!has_key_area_app[i] && has_key_area_app_source && has_aes_kek_gen_source && has_aes_key_gen_source) {
                Key16 kek{}, src_kek{};
                if (mk.decrypt_blocks(aes_kek_gen_source.data(), kek.data(), 16)) {
                    Aes128Ecb a1;
                    if (a1.init(kek) && a1.decrypt_blocks(key_area_app_source.data(), src_kek.data(), 16)) {
                        Aes128Ecb a2;
                        if (a2.init(src_kek) && a2.decrypt_blocks(aes_key_gen_source.data(), key_area_app[i].data(), 16))
                            has_key_area_app[i] = true;
                    }
                }
            }
        }
        return true;
    }

    void load_title_keys(const std::filesystem::path& path) {
        if (path.empty()) return;
        std::ifstream in(path);
        if (!in) return;
        std::string line;
        while (std::getline(in, line)) {
            if (auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string k = to_lower(trim(std::string_view(line).substr(0, eq)));
            std::string v = trim(std::string_view(line).substr(eq + 1));
            Key16 tk{};
            if (k.size() == 32 && parse_hex(v, tk.data(), 16)) title_keys[k] = tk;
        }
    }
};

// ---------------------------------------------------------------------------
// PFS0 reader (NSP container or NCA ExeFS)
// ---------------------------------------------------------------------------
struct Pfs0Entry {
    std::string name;
    std::uint64_t abs_offset = 0;
    std::uint64_t size = 0;
};

bool read_pfs0_from_file(std::ifstream& f, std::uint64_t base_offset, std::vector<Pfs0Entry>& entries, std::string& err) {
    f.seekg(static_cast<std::streamoff>(base_offset));
    std::uint8_t hdr[16];
    if (!f.read(reinterpret_cast<char*>(hdr), 16) || std::memcmp(hdr, "PFS0", 4) != 0)
        return err = "Not a valid PFS0/NSP archive", false;
    const std::uint32_t count = rd32(hdr + 4);
    const std::uint32_t strsz = rd32(hdr + 8);
    if (count > 65536 || strsz > (16u << 20)) return err = "Invalid PFS0 header", false;
    std::vector<std::uint8_t> table(static_cast<std::size_t>(count) * 24 + strsz);
    if (!f.read(reinterpret_cast<char*>(table.data()), static_cast<std::streamsize>(table.size())))
        return err = "Truncated PFS0 table", false;
    const std::uint64_t data_off = base_offset + 16 + static_cast<std::uint64_t>(count) * 24 + strsz;
    const std::uint8_t* strtab = table.data() + static_cast<std::size_t>(count) * 24;
    entries.clear();
    entries.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint8_t* e = table.data() + static_cast<std::size_t>(i) * 24;
        const std::uint64_t off = rd64(e + 0);
        const std::uint64_t sz = rd64(e + 8);
        const std::uint32_t noff = rd32(e + 16);
        if (noff >= strsz) return err = "Invalid PFS0 string offset", false;
        const char* p = reinterpret_cast<const char*>(strtab + noff);
        std::string name(p, strnlen(p, strsz - noff));
        entries.push_back({std::move(name), data_off + off, sz});
    }
    return true;
}

// ---------------------------------------------------------------------------
// NCA3 view inside an NSP file (supports AES-CTR streaming reads)
// ---------------------------------------------------------------------------
struct NcaSection {
    std::uint64_t start = 0;
    std::uint64_t end = 0;
    std::array<std::uint8_t, 0x200> fs{};
};

class NcaReader {
public:
    bool open_from_nsp(const std::filesystem::path& nsp_path, const KeySet& keys, std::uint64_t expected_tid,
                       bool want_bktr, std::string& err, std::string& wrong_id) {
        file_.open(nsp_path, std::ios::binary);
        if (!file_) return err = "Cannot open NSP: " + nsp_path.string(), false;
        std::vector<Pfs0Entry> ents;
        if (!read_pfs0_from_file(file_, 0, ents, err)) {
            wrong_id = want_bktr ? "update" : "game";
            return false;
        }

        // Collect encrypted titlekeys from any .tik inside the NSP.
        struct TikInfo {
            Key16 enc_tk{};
            int key_gen = 0;
        };
        std::unordered_map<std::string, TikInfo> tickets;
        for (const auto& e : ents) {
            if (e.name.size() < 4 || to_lower(e.name.substr(e.name.size() - 4)) != ".tik" || e.size < 0x2C0) continue;
            std::vector<std::uint8_t> tik(static_cast<std::size_t>(e.size));
            file_.seekg(static_cast<std::streamoff>(e.abs_offset));
            if (!file_.read(reinterpret_cast<char*>(tik.data()), static_cast<std::streamsize>(tik.size()))) continue;
            std::string rid = to_hex(tik.data() + 0x2A0, 16);
            TikInfo ti{};
            std::memcpy(ti.enc_tk.data(), tik.data() + 0x180, 16);
            std::uint8_t rev = tik[0x285];
            ti.key_gen = (rev > 0) ? (rev - 1) : 0;
            tickets[rid] = ti;
        }

        // Scan .nca entries for Program NCA (content_type == 0)
        bool found_any_nca = false;
        for (const auto& e : ents) {
            if (e.name.size() < 4 || to_lower(e.name.substr(e.name.size() - 4)) != ".nca") continue;
            if (e.name.size() >= 9 && to_lower(e.name.substr(e.name.size() - 9)) == ".cnmt.nca") continue;
            if (e.size < 0xC00) continue;

            std::uint8_t raw_hdr[0xC00], dec_hdr[0xC00];
            file_.seekg(static_cast<std::streamoff>(e.abs_offset));
            if (!file_.read(reinterpret_cast<char*>(raw_hdr), 0xC00)) continue;
            if (!xts_decrypt_sectors(keys.header_key, raw_hdr, dec_hdr, 0xC00, 0, 0x200)) continue;
            if (std::memcmp(dec_hdr + 0x200, "NCA3", 4) != 0) continue;
            found_any_nca = true;
            const std::uint8_t content_type = dec_hdr[0x205];
            if (content_type != 0) continue;  // 0 = Program NCA

            const std::uint64_t tid = rd64(dec_hdr + 0x210);
            const bool is_bktr = (dec_hdr[0x400 + 0x200 + 4] == 4);
            if (expected_tid != 0 && tid != expected_tid && tid != kArmsBaseTitleId) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "Wrong title ID 0x%016llx (expected 0x%016llx)",
                              static_cast<unsigned long long>(tid), static_cast<unsigned long long>(expected_tid));
                err = buf;
                wrong_id = want_bktr ? "update" : "game";
                return false;
            }
            if (want_bktr && !is_bktr) {
                err = "This NSP is not a Switch update (missing BKTR patch section)";
                wrong_id = "update";
                return false;
            }
            if (!want_bktr && is_bktr) {
                err = "This NSP is an update, not the base game";
                wrong_id = "game";
                return false;
            }

            // Resolve content decryption key (rights_id ticket / title.keys OR standard key area)
            bool has_rights_id = false;
            for (int i = 0; i < 16; ++i)
                if (dec_hdr[0x230 + i] != 0) has_rights_id = true;

            Key16 content_key{};
            if (has_rights_id) {
                const std::string rid = to_hex(dec_hdr + 0x230, 16);
                if (auto it = tickets.find(rid); it != tickets.end()) {
                    const int kg = it->second.key_gen;
                    if (kg < 0 || kg >= 32 || !keys.has_titlekek[kg]) {
                        char buf[128];
                        std::snprintf(buf, sizeof(buf), "prod.keys is missing master_key_%02x / titlekek_%02x", kg, kg);
                        err = buf;
                        wrong_id = "prod";
                        return false;
                    }
                    Aes128Ecb tk_aes;
                    if (!tk_aes.init(keys.titlekek[kg]) ||
                        !tk_aes.decrypt_blocks(it->second.enc_tk.data(), content_key.data(), 16)) {
                        err = "Failed to decrypt titlekey from NSP ticket";
                        wrong_id = "prod";
                        return false;
                    }
                } else if (auto tk_it = keys.title_keys.find(rid); tk_it != keys.title_keys.end()) {
                    // title.keys may store encrypted titlekey; derive key generation from NCA header
                    std::uint8_t kg_old = dec_hdr[0x206];
                    std::uint8_t kg_new = dec_hdr[0x220];
                    std::uint8_t kg_raw = std::max(kg_old, kg_new);
                    int kg = (kg_raw > 0) ? (kg_raw - 1) : 0;
                    if (kg < 0 || kg >= 32 || !keys.has_titlekek[kg]) {
                        err = "prod.keys is missing titlekek for title.keys entry";
                        wrong_id = "prod";
                        return false;
                    }
                    Aes128Ecb tk_aes;
                    if (!tk_aes.init(keys.titlekek[kg]) ||
                        !tk_aes.decrypt_blocks(tk_it->second.data(), content_key.data(), 16)) {
                        err = "Failed to decrypt titlekey from title.keys";
                        wrong_id = "title";
                        return false;
                    }
                } else {
                    err = "NSP has no .tik for rights_id " + rid + " (provide title.keys)";
                    wrong_id = "title";
                    return false;
                }
            } else {
                // Standard key area encryption: slot 2 (CTR key) at NCA header 0x320..0x330
                std::uint8_t kg_old = dec_hdr[0x206];
                std::uint8_t kg_new = dec_hdr[0x220];
                std::uint8_t kg_raw = std::max(kg_old, kg_new);
                int kg = (kg_raw > 0) ? (kg_raw - 1) : 0;
                if (kg < 0 || kg >= 32 || !keys.has_key_area_app[kg]) {
                    err = "prod.keys is missing key_area_key_application for standard-crypto NCA";
                    wrong_id = "prod";
                    return false;
                }
                Aes128Ecb ka_aes;
                if (!ka_aes.init(keys.key_area_app[kg]) || !ka_aes.decrypt_blocks(dec_hdr + 0x320, content_key.data(), 16)) {
                    err = "Failed to decrypt NCA key area";
                    wrong_id = "prod";
                    return false;
                }
            }

            if (!ctr_aes_.init(content_key)) {
                err = "Failed to initialize AES-CTR cipher";
                return false;
            }
            nca_base_ = e.abs_offset;
            title_id_ = tid;
            for (int i = 0; i < 4; ++i) {
                sections_[i].start = static_cast<std::uint64_t>(rd32(dec_hdr + 0x240 + i * 16)) * 0x200ull;
                sections_[i].end = static_cast<std::uint64_t>(rd32(dec_hdr + 0x244 + i * 16)) * 0x200ull;
                std::memcpy(sections_[i].fs.data(), dec_hdr + 0x400 + i * 0x200, 0x200);
            }
            return true;
        }
        if (!found_any_nca) {
            err = "Could not decrypt any NCA3 header (check prod.keys header_key)";
            wrong_id = "prod";
        } else {
            err = "No Program NCA found inside NSP";
            wrong_id = want_bktr ? "update" : "game";
        }
        return false;
    }

    std::array<std::uint8_t, 8> section_ctr8(int idx) const {
        std::array<std::uint8_t, 8> out{};
        for (int i = 0; i < 8; ++i) out[i] = sections_[idx].fs[0x140 + (7 - i)];
        return out;
    }

    const NcaSection& section(int idx) const { return sections_[idx]; }
    std::uint64_t title_id() const { return title_id_; }

    bool ctr_read(std::uint64_t abs_nca_off, std::uint8_t* dst, std::size_t size,
                  const std::array<std::uint8_t, 8>& ctr8) {
        if (size == 0) return true;
        const std::uint64_t aligned = abs_nca_off & ~15ull;
        const std::size_t lead = static_cast<std::size_t>(abs_nca_off - aligned);
        const std::size_t total = (lead + size + 15) & ~std::size_t(15);

        // Process in 64 KiB batches so AES-ECB runs at full hardware throughput.
        constexpr std::size_t kBatch = 65536;
        if (buf_raw_.size() < kBatch) {
            buf_raw_.resize(kBatch);
            buf_ctr_.resize(kBatch);
            buf_ks_.resize(kBatch);
        }

        file_.seekg(static_cast<std::streamoff>(nca_base_ + aligned));
        std::size_t done = 0;
        std::size_t out_pos = 0;
        std::uint64_t block_counter = aligned >> 4;
        while (done < total) {
            const std::size_t chunk = std::min(kBatch, total - done);
            if (!file_.read(reinterpret_cast<char*>(buf_raw_.data()), static_cast<std::streamsize>(chunk))) {
                // Allow EOF padding on last partial block
                const std::size_t got = static_cast<std::size_t>(file_.gcount());
                if (got == 0) return false;
                std::memset(buf_raw_.data() + got, 0, chunk - got);
                file_.clear();
            }
            const std::size_t blocks = chunk / 16;
            for (std::size_t b = 0; b < blocks; ++b) {
                std::uint8_t* iv = buf_ctr_.data() + b * 16;
                std::memcpy(iv, ctr8.data(), 8);
                std::uint64_t c = block_counter++;
                for (int i = 0; i < 8; ++i) iv[15 - i] = static_cast<std::uint8_t>((c >> (i * 8)) & 0xFF);
            }
            if (!ctr_aes_.encrypt_blocks(buf_ctr_.data(), buf_ks_.data(), chunk)) return false;
            const std::size_t skip = (done == 0) ? lead : 0;
            const std::size_t avail = chunk - skip;
            const std::size_t take = std::min(avail, size - out_pos);
            for (std::size_t i = 0; i < take; ++i) dst[out_pos + i] = buf_raw_[skip + i] ^ buf_ks_[skip + i];
            out_pos += take;
            done += chunk;
        }
        return true;
    }

private:
    std::ifstream file_;
    std::uint64_t nca_base_ = 0;
    std::uint64_t title_id_ = 0;
    NcaSection sections_[4]{};
    Aes128Ecb ctr_aes_;
    std::vector<std::uint8_t> buf_raw_, buf_ctr_, buf_ks_;
};

// ---------------------------------------------------------------------------
// BKTR Patched RomFS storage (exact port of src/tools/extract_update_romfs.py)
// ---------------------------------------------------------------------------
struct RelocEntry {
    std::uint64_t virt = 0;
    std::uint64_t phys = 0;
    std::int32_t storage = 0;
};

struct SubEntry {
    std::uint64_t off = 0;
    std::uint32_t ctr_val = 0;
};

class PatchedRomfs {
public:
    bool init(NcaReader& base, NcaReader& upd, std::string& err) {
        base_ = &base;
        upd_ = &upd;
        base_start_ = base.section(1).start;
        base_ctr8_ = base.section_ctr8(1);
        upd_start_ = upd.section(1).start;
        upd_ctr8_ = upd.section_ctr8(1);

        const auto& fs = upd.section(1).fs;
        if (fs[4] != 4) return err = "Update NCA section 1 is not BKTR-encrypted", false;
        if (std::memcmp(fs.data() + 0x110, "BKTR", 4) != 0 || std::memcmp(fs.data() + 0x130, "BKTR", 4) != 0)
            return err = "BKTR headers not found in update NCA", false;

        const std::uint64_t reloc_off = rd64(fs.data() + 0x100);
        const std::uint64_t reloc_sz = rd64(fs.data() + 0x108);
        const std::uint64_t sub_off = rd64(fs.data() + 0x120);
        const std::uint64_t sub_sz = rd64(fs.data() + 0x128);

        std::vector<std::uint8_t> reloc_blob(static_cast<std::size_t>(reloc_sz));
        std::vector<std::uint8_t> sub_blob(static_cast<std::size_t>(sub_sz));
        if (!upd.ctr_read(upd_start_ + reloc_off, reloc_blob.data(), reloc_blob.size(), upd_ctr8_) ||
            !upd.ctr_read(upd_start_ + sub_off, sub_blob.data(), sub_blob.size(), upd_ctr8_))
            return err = "Failed to read BKTR bucket trees", false;

        // Parse relocation bucket tree (entry size = 0x14)
        {
            const std::int32_t n_sets = rdi32(reloc_blob.data() + 4);
            virtual_size_ = static_cast<std::uint64_t>(rdi64(reloc_blob.data() + 8));
            for (std::int32_t s = 0; s < n_sets; ++s) {
                const std::uint64_t node_base = kBktrNodeSize * static_cast<std::uint64_t>(1 + s);
                if (node_base + 0x10 > reloc_blob.size()) return err = "Truncated BKTR relocation tree", false;
                const std::int32_t count = rdi32(reloc_blob.data() + node_base + 4);
                for (std::int32_t e = 0; e < count; ++e) {
                    const std::uint64_t o = node_base + 0x10 + static_cast<std::uint64_t>(e) * 0x14;
                    if (o + 0x14 > reloc_blob.size()) return err = "Truncated BKTR relocation entry", false;
                    reloc_.push_back({rd64(reloc_blob.data() + o), rd64(reloc_blob.data() + o + 8),
                                      rdi32(reloc_blob.data() + o + 16)});
                }
            }
        }
        // Parse subsection bucket tree (entry size = 0x10)
        {
            const std::int32_t n_sets = rdi32(sub_blob.data() + 4);
            patch_size_ = static_cast<std::uint64_t>(rdi64(sub_blob.data() + 8));
            for (std::int32_t s = 0; s < n_sets; ++s) {
                const std::uint64_t node_base = kBktrNodeSize * static_cast<std::uint64_t>(1 + s);
                if (node_base + 0x10 > sub_blob.size()) return err = "Truncated BKTR subsection tree", false;
                const std::int32_t count = rdi32(sub_blob.data() + node_base + 4);
                for (std::int32_t e = 0; e < count; ++e) {
                    const std::uint64_t o = node_base + 0x10 + static_cast<std::uint64_t>(e) * 0x10;
                    if (o + 0x10 > sub_blob.size()) return err = "Truncated BKTR subsection entry", false;
                    sub_.push_back({rd64(sub_blob.data() + o), rd32(sub_blob.data() + o + 12)});
                }
            }
        }
        if (reloc_.empty() || sub_.empty()) return err = "Empty BKTR tables", false;
        return true;
    }

    bool read(std::uint64_t off, std::uint8_t* dst, std::size_t size) {
        std::size_t pos = 0;
        while (pos < size) {
            auto it = std::upper_bound(reloc_.begin(), reloc_.end(), off,
                                       [](std::uint64_t v, const RelocEntry& e) { return v < e.virt; });
            if (it == reloc_.begin()) return false;
            const std::size_t idx = static_cast<std::size_t>(it - reloc_.begin() - 1);
            const auto& r = reloc_[idx];
            const std::uint64_t nxt = (idx + 1 < reloc_.size()) ? reloc_[idx + 1].virt : virtual_size_;
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(size - pos, nxt - off));
            const std::uint64_t phys = r.phys + (off - r.virt);
            if (r.storage == 0) {
                if (!base_->ctr_read(base_start_ + phys, dst + pos, n, base_ctr8_)) return false;
            } else {
                if (!read_patch(phys, dst + pos, n)) return false;
            }
            off += n;
            pos += n;
        }
        return true;
    }

private:
    bool read_patch(std::uint64_t off, std::uint8_t* dst, std::size_t size) {
        std::size_t pos = 0;
        while (pos < size) {
            auto it = std::upper_bound(sub_.begin(), sub_.end(), off,
                                       [](std::uint64_t v, const SubEntry& e) { return v < e.off; });
            if (it == sub_.begin()) return false;
            const std::size_t idx = static_cast<std::size_t>(it - sub_.begin() - 1);
            const std::uint64_t nxt = (idx + 1 < sub_.size()) ? sub_[idx + 1].off : patch_size_;
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(size - pos, nxt - off));
            std::array<std::uint8_t, 8> ctr8 = upd_ctr8_;
            const std::uint32_t cv = sub_[idx].ctr_val;
            ctr8[4] = static_cast<std::uint8_t>((cv >> 24) & 0xFF);
            ctr8[5] = static_cast<std::uint8_t>((cv >> 16) & 0xFF);
            ctr8[6] = static_cast<std::uint8_t>((cv >> 8) & 0xFF);
            ctr8[7] = static_cast<std::uint8_t>(cv & 0xFF);
            if (!upd_->ctr_read(upd_start_ + off, dst + pos, n, ctr8)) return false;
            off += n;
            pos += n;
        }
        return true;
    }

    NcaReader* base_ = nullptr;
    NcaReader* upd_ = nullptr;
    std::uint64_t base_start_ = 0, upd_start_ = 0;
    std::array<std::uint8_t, 8> base_ctr8_{}, upd_ctr8_{};
    std::vector<RelocEntry> reloc_;
    std::vector<SubEntry> sub_;
    std::uint64_t virtual_size_ = 0, patch_size_ = 0;
};

bool extract_exefs_from_nca(NcaReader& upd, const std::filesystem::path& exefs_out, std::string& err) {
    const auto& sec0 = upd.section(0);
    const std::uint64_t pfs0_rel = rd64(sec0.fs.data() + 0x40);
    const std::uint64_t pfs0_abs = sec0.start + pfs0_rel;
    const auto ctr8 = upd.section_ctr8(0);

    std::uint8_t hdr[16];
    if (!upd.ctr_read(pfs0_abs, hdr, 16, ctr8) || std::memcmp(hdr, "PFS0", 4) != 0)
        return err = "Failed to decrypt ExeFS PFS0 header from update NCA (wrong keys?)", false;
    const std::uint32_t count = rd32(hdr + 4);
    const std::uint32_t strsz = rd32(hdr + 8);
    if (count == 0 || count > 4096 || strsz > (4u << 20)) return err = "Invalid ExeFS PFS0 header", false;

    std::vector<std::uint8_t> table(static_cast<std::size_t>(count) * 24 + strsz);
    if (!upd.ctr_read(pfs0_abs + 16, table.data(), table.size(), ctr8)) return err = "Failed to read ExeFS PFS0 table", false;
    const std::uint64_t data_off = pfs0_abs + 16 + static_cast<std::uint64_t>(count) * 24 + strsz;
    const std::uint8_t* strtab = table.data() + static_cast<std::size_t>(count) * 24;

    std::error_code ec;
    std::filesystem::create_directories(exefs_out, ec);
    std::vector<std::uint8_t> buf(4u << 20);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint8_t* e = table.data() + static_cast<std::size_t>(i) * 24;
        const std::uint64_t off = rd64(e + 0);
        const std::uint64_t sz = rd64(e + 8);
        const std::uint32_t noff = rd32(e + 16);
        if (noff >= strsz) continue;
        const char* p = reinterpret_cast<const char*>(strtab + noff);
        std::string name(p, strnlen(p, strsz - noff));
        if (name.empty() || name.find("..") != std::string::npos) continue;

        std::ofstream out(exefs_out / name, std::ios::binary | std::ios::trunc);
        if (!out) return err = "Cannot write ExeFS file: " + name, false;
        std::uint64_t done = 0;
        while (done < sz) {
            const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(buf.size(), sz - done));
            if (!upd.ctr_read(data_off + off + done, buf.data(), chunk, ctr8))
                return err = "Failed reading ExeFS file: " + name, false;
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(chunk));
            if (!out) return err = "Disk write failed for ExeFS file: " + name, false;
            done += chunk;
        }
    }
    return true;
}

}  // namespace

std::filesystem::path resolve_main_binary_path(const std::filesystem::path& extracted_dir) {
    const auto nso = extracted_dir / "exefs" / "main";
    if (std::filesystem::is_regular_file(nso)) return nso;
    return extracted_dir / "exefs" / "main.elf";
}

std::filesystem::path resolve_sdk_binary_path(const std::filesystem::path& extracted_dir) {
    const auto nso = extracted_dir / "exefs" / "sdk";
    if (std::filesystem::is_regular_file(nso)) return nso;
    return extracted_dir / "exefs" / "sdk.elf";
}

bool has_extracted_game_files(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir / "romfs")) return false;
    return std::filesystem::is_regular_file(dir / "exefs" / "main") ||
           std::filesystem::is_regular_file(dir / "exefs" / "main.elf");
}

std::filesystem::path find_prod_keys(const std::filesystem::path& hint_dir) {
    std::vector<std::filesystem::path> candidates;
    if (!hint_dir.empty()) {
        candidates.push_back(hint_dir / "prod.keys");
        if (hint_dir.has_parent_path()) candidates.push_back(hint_dir.parent_path() / "prod.keys");
    }
    candidates.push_back("prod.keys");
    candidates.push_back(std::filesystem::path("extracted") / "prod.keys");
    candidates.push_back(std::filesystem::path("nsp") / "prod.keys");
    if (const char* up = std::getenv("USERPROFILE"); up && up[0]) {
        candidates.push_back(std::filesystem::path(up) / ".switch" / "prod.keys");
    }
    for (const auto& c : candidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(c, ec)) return c;
    }
    return {};
}

std::optional<DetectedNspPair> detect_nsp_pair_in_dir(const std::filesystem::path& dir,
                                                      const std::filesystem::path& prod_keys_override,
                                                      const std::filesystem::path& title_keys_override) {
    std::filesystem::path prod_keys = prod_keys_override.empty() ? find_prod_keys(dir) : prod_keys_override;
    if (prod_keys.empty() || !std::filesystem::is_regular_file(prod_keys)) return std::nullopt;

    KeySet keys;
    std::string err;
    if (!keys.load_prod_keys(prod_keys, err)) return std::nullopt;
    std::filesystem::path title_keys = title_keys_override;
    if (title_keys.empty() && std::filesystem::is_regular_file(prod_keys.parent_path() / "title.keys"))
        title_keys = prod_keys.parent_path() / "title.keys";
    keys.load_title_keys(title_keys);

    std::vector<std::filesystem::path> search_dirs;
    if (!dir.empty() && std::filesystem::is_directory(dir)) search_dirs.push_back(dir);
    if (dir == "extracted" && std::filesystem::is_directory("nsp")) search_dirs.push_back("nsp");

    DetectedNspPair out{};
    out.prod_keys = prod_keys;
    out.title_keys = title_keys;

    for (const auto& sd : search_dirs) {
        std::error_code ec;
        for (const auto& ent : std::filesystem::directory_iterator(sd, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            if (to_lower(ent.path().extension().string()) != ".nsp") continue;
            std::string dummy_err, dummy_wrong;
            NcaReader probe;
            if (out.base_nsp.empty() && probe.open_from_nsp(ent.path(), keys, kArmsBaseTitleId, false, dummy_err, dummy_wrong)) {
                out.base_nsp = ent.path();
            } else if (out.update_nsp.empty() &&
                       probe.open_from_nsp(ent.path(), keys, kArmsUpdateTitleId, true, dummy_err, dummy_wrong)) {
                out.update_nsp = ent.path();
            }
        }
        if (!out.base_nsp.empty() && !out.update_nsp.empty()) return out;
    }
    return std::nullopt;
}

ExtractResult extract_arms_nsp(const std::filesystem::path& base_nsp, const std::filesystem::path& update_nsp,
                               const std::filesystem::path& prod_keys, const std::filesystem::path& title_keys,
                               const std::filesystem::path& out_dir,
                               const std::function<void(float, const std::string&)>& on_progress) {
    auto report = [&](float p, const std::string& msg) {
        if (on_progress) on_progress(p, msg);
    };

    ExtractResult res{};
    if (prod_keys.empty() || !std::filesystem::is_regular_file(prod_keys)) {
        res.error = "Missing prod.keys file.";
        res.wrong_input_id = "prod";
        return res;
    }
    if (base_nsp.empty() || !std::filesystem::is_regular_file(base_nsp)) {
        res.error = "Missing ARMS base NSP file.";
        res.wrong_input_id = "game";
        return res;
    }
    if (update_nsp.empty() || !std::filesystem::is_regular_file(update_nsp)) {
        res.error = "Missing ARMS v5.4.1 update NSP file.";
        res.wrong_input_id = "update";
        return res;
    }

    // Remove any stale completion marker so an interrupted run never appears complete.
    std::error_code ec;
    const auto marker = out_dir / ".prepared_v1";
    std::filesystem::remove(marker, ec);

    report(0.02f, "Loading Switch keys...");
    KeySet keys;
    if (!keys.load_prod_keys(prod_keys, res.error)) {
        res.wrong_input_id = "prod";
        return res;
    }
    keys.load_title_keys(title_keys);

    report(0.05f, "Opening ARMS base NSP...");
    NcaReader base_nca;
    if (!base_nca.open_from_nsp(base_nsp, keys, kArmsBaseTitleId, false, res.error, res.wrong_input_id)) return res;

    report(0.08f, "Opening ARMS update v5.4.1 NSP...");
    NcaReader upd_nca;
    if (!upd_nca.open_from_nsp(update_nsp, keys, kArmsUpdateTitleId, true, res.error, res.wrong_input_id)) return res;

    report(0.10f, "Extracting ExeFS...");
    if (!extract_exefs_from_nca(upd_nca, out_dir / "exefs", res.error)) {
        res.wrong_input_id = "prod";
        return res;
    }

    report(0.15f, "Reading BKTR patched RomFS tables...");
    PatchedRomfs romfs;
    if (!romfs.init(base_nca, upd_nca, res.error)) return res;

    // IVFC level 5 data offset in update NCA section 1 FS header: 0x18 + 5 * 0x18 = 0x90
    const std::uint64_t ivfc_data = rd64(upd_nca.section(1).fs.data() + 0x90);
    std::uint8_t rhdr[0x50];
    if (!romfs.read(ivfc_data, rhdr, 0x50) || rd64(rhdr) != 0x50) {
        res.error = "Invalid RomFS header (wrong keys or mismatched base/update NSP)";
        return res;
    }
    const std::uint64_t dm_off = rd64(rhdr + 0x18);
    const std::uint64_t dm_sz = rd64(rhdr + 0x20);
    const std::uint64_t fm_off = rd64(rhdr + 0x38);
    const std::uint64_t fm_sz = rd64(rhdr + 0x40);
    const std::uint64_t data_off = rd64(rhdr + 0x48);

    std::vector<std::uint8_t> dirs(static_cast<std::size_t>(dm_sz));
    std::vector<std::uint8_t> files(static_cast<std::size_t>(fm_sz));
    if (!romfs.read(ivfc_data + dm_off, dirs.data(), dirs.size()) ||
        !romfs.read(ivfc_data + fm_off, files.data(), files.size())) {
        res.error = "Failed to read RomFS metadata tables";
        return res;
    }

    auto dir_path = [&](std::uint32_t o) -> std::string {
        std::vector<std::string> parts;
        while (o != 0xFFFFFFFFu && o + 0x18 <= dirs.size()) {
            const std::uint32_t parent = rd32(dirs.data() + o);
            const std::uint32_t nlen = rd32(dirs.data() + o + 0x14);
            if (nlen > 0 && o + 0x18 + nlen <= dirs.size())
                parts.emplace_back(reinterpret_cast<const char*>(dirs.data() + o + 0x18), nlen);
            if (parent == o) break;
            o = parent;
        }
        std::string full;
        for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
            if (!full.empty()) full.push_back('/');
            full += *it;
        }
        return full;
    };

    struct RomFile {
        std::string rel;
        std::uint64_t off = 0;
        std::uint64_t size = 0;
    };
    std::vector<RomFile> rom_files;
    std::uint64_t total_bytes = 0;
    std::size_t pos = 0;
    while (pos + 0x20 <= files.size()) {
        const std::uint32_t parent = rd32(files.data() + pos + 0);
        const std::uint64_t foff = rd64(files.data() + pos + 8);
        const std::uint64_t fsz = rd64(files.data() + pos + 16);
        const std::uint32_t nlen = rd32(files.data() + pos + 28);
        if (pos + 0x20 + nlen > files.size()) break;
        std::string name(reinterpret_cast<const char*>(files.data() + pos + 0x20), nlen);
        std::string dp = dir_path(parent);
        std::string rel = dp.empty() ? name : (dp + "/" + name);
        rom_files.push_back({std::move(rel), ivfc_data + data_off + foff, fsz});
        total_bytes += fsz;
        pos += (0x20 + nlen + 3) & ~std::size_t(3);
    }

    const auto romfs_out = out_dir / "romfs";
    std::filesystem::create_directories(romfs_out, ec);
    std::vector<std::uint8_t> io_buf(4u << 20);
    std::uint64_t written_bytes = 0;
    float last_reported = 0.15f;

    for (std::size_t idx = 0; idx < rom_files.size(); ++idx) {
        const auto& rf = rom_files[idx];
        const std::u8string rel_u8(reinterpret_cast<const char8_t*>(rf.rel.data()), rf.rel.size());
        const auto dst = romfs_out / std::filesystem::path(rel_u8);
        std::filesystem::create_directories(dst.parent_path(), ec);
        std::ofstream out(dst, std::ios::binary | std::ios::trunc);
        if (!out) {
            res.error = "Cannot create RomFS file: " + rf.rel;
            return res;
        }
        std::uint64_t done = 0;
        while (done < rf.size) {
            const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(io_buf.size(), rf.size - done));
            if (!romfs.read(rf.off + done, io_buf.data(), chunk)) {
                res.error = "Failed decrypting RomFS file: " + rf.rel;
                return res;
            }
            out.write(reinterpret_cast<const char*>(io_buf.data()), static_cast<std::streamsize>(chunk));
            if (!out) {
                res.error = "Disk write failed for RomFS file: " + rf.rel;
                return res;
            }
            done += chunk;
            written_bytes += chunk;
        }
        const float frac = total_bytes ? (0.15f + 0.83f * (static_cast<float>(written_bytes) / static_cast<float>(total_bytes))) : 0.98f;
        if (frac - last_reported >= 0.02f || idx + 1 == rom_files.size()) {
            last_reported = frac;
            char msg[128];
            std::snprintf(msg, sizeof(msg), "Extracting RomFS (%zu / %zu files)...", idx + 1, rom_files.size());
            report(frac, msg);
        }
    }

    // Write completion marker last
    {
        std::ofstream m(marker, std::ios::binary | std::ios::trunc);
        m << "arms-vr-v1\n";
    }
    report(1.0f, "Extraction complete");
    res.ok = true;
    return res;
}

}  // namespace armsvr

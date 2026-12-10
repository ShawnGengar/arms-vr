// nn::util binary-resource helpers: BinaryFileHeader and RelocationTable, the container the SDK's BNTX/BFRES-like
// files share. Layouts (little endian, 64-bit target), as used by Nintendo's resource tools:
//   BinaryFileHeader (0x20): u64 signature @0, u8 micro @8, u8 minor @9, u16 major @0xA, u16 byte order mark (0xFEFF)
//     @0xC, u8 alignment shift @0xE, u8 address size @0xF, u32 file name offset @0x10, u16 flags @0x14,
//     u16 first block offset @0x16, u32 relocation table offset @0x18, u32 file size @0x1C
//   RelocationTable ('_RLT'): u32 signature, u32 position (of the table in the file), u32 section count, u32 pad,
//     sections[count] of {u64 pointer, u32 position, u32 size, u32 entry index, u32 entry count} (0x18 each), then
//     entries of {u32 position, u16 struct count, u8 offset count, u8 padding count} (8 each).
//   Relocation turns the file-relative u64 offsets listed by the entries into absolute pointers.
// Checked against the game's shader archive (FSHA): signature, table position and section fields match. Relocate() also
// reports any produced pointer that falls outside the file.
#include "runtime/hle.h"

namespace armsvr {
namespace {

constexpr std::uint32_t kRelt = 0x544C525F;  // "_RLT"

// bool BinaryFileHeader::IsValid(int64 signature, int major, int minor, int micro) const
// shortcut: only the signature and the byte order are checked; the version is not compared (the game's own assets).
void header_is_valid(GuestContext& c, GuestMemory& m) {
    const GuestAddr h = c.x[0];
    c.x[0] = m.contains(h, 0x20) && m.read<std::uint64_t>(h) == c.x[1] && m.read<std::uint16_t>(h + 0xC) == 0xFEFF;
}
// BinaryBlockHeader* BinaryFileHeader::GetFirstBlock()
void header_first_block(GuestContext& c, GuestMemory& m) {
    const GuestAddr h = c.x[0];
    const std::uint16_t off = m.contains(h, 0x20) ? m.read<std::uint16_t>(h + 0x16) : 0;
    c.x[0] = off ? h + off : 0;
}
// RelocationTable* BinaryFileHeader::GetRelocationTable()
void header_relocation_table(GuestContext& c, GuestMemory& m) {
    const GuestAddr h = c.x[0];
    const std::uint32_t off = m.contains(h, 0x20) ? m.read<std::uint32_t>(h + 0x18) : 0;
    c.x[0] = off ? h + off : 0;
}

// bool BinaryFileHeader::IsRelocated() const: flag bit 0 of the u16 @0x14, set by Relocate()
void header_is_relocated(GuestContext& c, GuestMemory& m) {
    c.x[0] = m.contains(c.x[0], 0x20) && (m.read<std::uint16_t>(c.x[0] + 0x14) & 1);
}

void relocate(GuestContext& c, GuestMemory& m) {  // void RelocationTable::Relocate()
    const GuestAddr t = c.x[0];
    if (!m.contains(t, 0x10) || m.read<std::uint32_t>(t) != kRelt) throw GuestStop{"RelocationTable::Relocate: no '_RLT' signature", c.x[30]};
    const GuestAddr base = t - m.read<std::uint32_t>(t + 4);  // the file header
    const std::uint32_t sections = m.read<std::uint32_t>(t + 8);
    const GuestAddr entries = t + 0x10 + sections * 0x18ull;
    const std::uint32_t file_size = m.contains(base, 0x20) ? m.read<std::uint32_t>(base + 0x1C) : 0;
    if (m.contains(base, 0x20)) m.write<std::uint16_t>(base + 0x14, m.read<std::uint16_t>(base + 0x14) | 1);  // relocated
    std::uint64_t count = 0, outside = 0;
    for (std::uint32_t s = 0; s < sections; ++s) {
        const GuestAddr sec = t + 0x10 + s * 0x18ull;
        const std::uint32_t pos = m.read<std::uint32_t>(sec + 8), first = m.read<std::uint32_t>(sec + 0x10), n = m.read<std::uint32_t>(sec + 0x14);
        m.write<std::uint64_t>(sec, base + pos);  // the section's own pointer
        for (std::uint32_t e = first; e < first + n; ++e) {
            const GuestAddr ent = entries + e * 8ull;
            const std::uint32_t position = m.read<std::uint32_t>(ent);
            const std::uint32_t structs = m.read<std::uint16_t>(ent + 4), offsets = m.read<std::uint8_t>(ent + 6), padding = m.read<std::uint8_t>(ent + 7);
            for (std::uint32_t i = 0; i < structs; ++i)
                for (std::uint32_t j = 0; j < offsets; ++j) {
                    const GuestAddr at = base + position + (static_cast<std::uint64_t>(i) * (offsets + padding) + j) * 8;
                    if (!m.contains(at, 8)) throw GuestStop{"RelocationTable::Relocate: entry outside guest memory", c.x[30]};
                    const std::uint64_t v = m.read<std::uint64_t>(at);
                    if (!v) continue;
                    m.write<std::uint64_t>(at, base + v);
                    ++count;
                    if (file_size && v > file_size) ++outside;
                }
        }
    }
    if (outside) log("nn::util::RelocationTable::Relocate: %llu of %llu pointers fall outside the %u-byte file (layout assumption wrong?)",
                     static_cast<unsigned long long>(outside), static_cast<unsigned long long>(count), file_size);
}

// ---- the rest of BinaryFileHeader / BinaryBlockHeader (const getters) ----
void header_file_size(GuestContext& c, GuestMemory& m) { c.x[0] = m.contains(c.x[0], 0x20) ? m.read<std::uint32_t>(c.x[0] + 0x1C) : 0; }
void header_alignment(GuestContext& c, GuestMemory& m) { c.x[0] = m.contains(c.x[0], 0x20) ? 1ull << (m.read<std::uint8_t>(c.x[0] + 0xE) & 31) : 1; }
void header_is_endian_reverse(GuestContext& c, GuestMemory& m) { c.x[0] = m.contains(c.x[0], 0x20) && m.read<std::uint16_t>(c.x[0] + 0xC) != 0xFEFF; }
void header_is_alignment_valid(GuestContext& c, GuestMemory& m) {  // the header itself must sit on the alignment it declares
    c.x[0] = m.contains(c.x[0], 0x20) && (c.x[0] & ((1ull << (m.read<std::uint8_t>(c.x[0] + 0xE) & 31)) - 1)) == 0;
}
void header_is_signature_valid(GuestContext& c, GuestMemory& m) { c.x[0] = m.contains(c.x[0], 8) && m.read<std::uint64_t>(c.x[0]) == c.x[1]; }
void block_size(GuestContext& c, GuestMemory& m) { c.x[0] = m.contains(c.x[0], 0x10) ? m.read<std::uint32_t>(c.x[0] + 8) : 0; }  // BinaryBlockHeader: sig, next, size, pad

// ---- UTF-8 ----
// CharacterEncodingResult: Success = 0, InvalidFormat = 1
std::uint32_t utf8_length(std::uint8_t lead) { return lead < 0x80 ? 1 : (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 0; }
void utf8_to_utf32(GuestContext& c, GuestMemory& m) {  // (uint32_t* out, const char* in)
    if (!m.contains(c.x[0], 4) || !m.contains(c.x[1], 4)) return void(c.x[0] = 1);
    const std::uint8_t* p = m.host(c.x[1]);
    const std::uint32_t n = utf8_length(p[0]);
    if (!n) return void(c.x[0] = 1);
    std::uint32_t cp = n == 1 ? p[0] : p[0] & (0xFF >> (n + 1));
    for (std::uint32_t i = 1; i < n; ++i) {
        if ((p[i] & 0xC0) != 0x80) return void(c.x[0] = 1);
        cp = (cp << 6) | (p[i] & 0x3F);
    }
    m.write<std::uint32_t>(c.x[0], cp);
    c.x[0] = 0;
}
void pick_out_utf8(GuestContext& c, GuestMemory& m) {  // (char* out (4 bytes), const char** in): copies one character, advances *in
    if (!m.contains(c.x[0], 4) || !m.contains(c.x[1], 8)) return void(c.x[0] = 1);
    const GuestAddr s = m.read<std::uint64_t>(c.x[1]);
    if (!m.contains(s, 4)) return void(c.x[0] = 1);
    const std::uint32_t n = utf8_length(m.host(s)[0]);
    if (!n) return void(c.x[0] = 1);
    std::memset(m.host(c.x[0]), 0, 4);
    std::memcpy(m.host(c.x[0]), m.host(s), n);
    m.write<std::uint64_t>(c.x[1], s + n);
    c.x[0] = 0;
}

// const char* ReferSymbol(const void*): a symbol is a u16 length followed by its characters.
void refer_symbol(GuestContext& c, GuestMemory&) { c.x[0] = c.x[0] ? c.x[0] + 2 : 0; }

}  // namespace

void register_nn_util(HleTable& t) {
    t.add("_ZNK2nn4util16BinaryFileHeader7IsValidEliii", header_is_valid);
    t.add("_ZN2nn4util16BinaryFileHeader13GetFirstBlockEv", header_first_block);
    t.add("_ZN2nn4util16BinaryFileHeader18GetRelocationTableEv", header_relocation_table);
    t.add("_ZN2nn4util15RelocationTable8RelocateEv", relocate);
    t.add("_ZNK2nn4util16BinaryFileHeader11IsRelocatedEv", header_is_relocated);
    t.add("_ZNK2nn4util16BinaryFileHeader11GetFileSizeEv", header_file_size);
    t.add("_ZNK2nn4util16BinaryFileHeader12GetAlignmentEv", header_alignment);
    t.add("_ZNK2nn4util16BinaryFileHeader13GetFirstBlockEv", header_first_block);
    t.add("_ZNK2nn4util16BinaryFileHeader15IsEndianReverseEv", header_is_endian_reverse);
    t.add("_ZNK2nn4util16BinaryFileHeader16IsAlignmentValidEv", header_is_alignment_valid);
    t.add("_ZNK2nn4util16BinaryFileHeader16IsSignatureValidEl", header_is_signature_valid);
    t.add("_ZNK2nn4util17BinaryBlockHeader12GetBlockSizeEv", block_size);
    t.add("_ZN2nn4util27ConvertCharacterUtf8ToUtf32EPjPKc", utf8_to_utf32);
    t.add("_ZN2nn4util30PickOutCharacterFromUtf8StringEPcPPKc", pick_out_utf8);
    t.add("_ZN2nn4util11ReferSymbolEPKv", refer_symbol);
}

}  // namespace armsvr

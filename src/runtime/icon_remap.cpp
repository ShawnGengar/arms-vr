#include "runtime/icon_remap.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace armsvr {
namespace {

template <class T> T read_le(const std::uint8_t* p) {
    T v{};
    std::memcpy(&v, p, sizeof(v));
    return v;
}

template <class T> void write_le(std::uint8_t* p, T v) { std::memcpy(p, &v, sizeof(v)); }

struct CmapGlyphRef {
    std::size_t offset = 0;  // byte offset of uint16_t glyph index within the BFFNT buffer
};

// Validates and finds the byte offset of the 16-bit glyph index for `codepoint` inside one CMAP block.
bool find_in_cmap(const std::uint8_t* data, std::size_t size, std::size_t block_off, std::uint32_t ffnt_version,
                  std::uint32_t codepoint, std::size_t& out_glyph_off) {
    const std::size_t min_hdr = (ffnt_version >= 0x04000000u) ? 0x18u : 0x14u;
    if (block_off > size || size - block_off < min_hdr) return false;
    if (std::memcmp(data + block_off, "CMAP", 4) != 0) return false;
    const std::uint32_t block_size = read_le<std::uint32_t>(data + block_off + 4);
    if (block_size < min_hdr || block_off + block_size > size) return false;

    std::uint32_t code_begin = 0, code_end = 0;
    std::uint16_t method = 0;
    std::size_t payload_off = 0;
    if (ffnt_version >= 0x04000000u) {
        code_begin = read_le<std::uint32_t>(data + block_off + 0x08);
        code_end = read_le<std::uint32_t>(data + block_off + 0x0C);
        method = read_le<std::uint16_t>(data + block_off + 0x10);
        // 0x12: reserved uint16_t, 0x14: next_cmap_offset uint32_t
        payload_off = block_off + 0x18;
    } else {
        code_begin = read_le<std::uint16_t>(data + block_off + 0x08);
        code_end = read_le<std::uint16_t>(data + block_off + 0x0A);
        method = read_le<std::uint16_t>(data + block_off + 0x0C);
        // 0x0E: reserved uint16_t, 0x10: next_cmap_offset uint32_t
        payload_off = block_off + 0x14;
    }

    if (code_end < code_begin || codepoint < code_begin || codepoint > code_end) return false;
    const std::size_t block_end = block_off + block_size;

    if (method == 1) {  // Table mapping: uint16_t glyph_indices[code_end - code_begin + 1]
        const std::size_t idx = static_cast<std::size_t>(codepoint - code_begin);
        const std::size_t off = payload_off + idx * 2u;
        if (off + 2u > block_end) return false;
        const std::uint16_t glyph = read_le<std::uint16_t>(data + off);
        if (glyph == 0xFFFFu) return false;
        out_glyph_off = off;
        return true;
    }
    if (method == 2) {  // Scan mapping: uint16_t count, followed by pairs
        if (payload_off + 2u > block_end) return false;
        const std::uint16_t count = read_le<std::uint16_t>(data + payload_off);
        const std::size_t entry_size = (ffnt_version >= 0x04000000u) ? 8u : 4u;
        const std::size_t entries_off = payload_off + ((ffnt_version >= 0x04000000u) ? 4u : 2u);
        if (entries_off + static_cast<std::size_t>(count) * entry_size > block_end) return false;
        for (std::uint16_t i = 0; i < count; ++i) {
            const std::size_t eo = entries_off + static_cast<std::size_t>(i) * entry_size;
            const std::uint32_t cc =
                (ffnt_version >= 0x04000000u) ? read_le<std::uint32_t>(data + eo) : read_le<std::uint16_t>(data + eo);
            if (cc == codepoint) {
                const std::size_t go = eo + ((ffnt_version >= 0x04000000u) ? 4u : 2u);
                const std::uint16_t glyph = read_le<std::uint16_t>(data + go);
                if (glyph == 0xFFFFu) return false;
                out_glyph_off = go;
                return true;
            }
        }
    }
    return false;
}

}  // namespace

IconRemapResult remap_bffnt_button_icons(std::uint8_t* data, std::size_t size, bool swap_ab_xy) {
    IconRemapResult res{};
    if (!data || size < 0x20u) return res;
    if (std::memcmp(data, "FFNT", 4) != 0) return res;
    if (read_le<std::uint16_t>(data + 0x04) != 0xFEFFu) return res;
    const std::uint16_t hdr_size = read_le<std::uint16_t>(data + 0x06);
    const std::uint32_t version = read_le<std::uint32_t>(data + 0x08);
    const std::uint32_t file_size = read_le<std::uint32_t>(data + 0x0C);
    if (hdr_size < 0x14u || hdr_size > size || file_size > size || file_size < hdr_size) return res;

    // FINF starts right after FFNT header; CmapOffset is at FINF + 0x18 (pointing to CMAP data after 8B block header).
    if (hdr_size + 0x20u > file_size || std::memcmp(data + hdr_size, "FINF", 4) != 0) return res;
    const std::uint32_t finf_size = read_le<std::uint32_t>(data + hdr_size + 4);
    if (finf_size < 0x20u || hdr_size + finf_size > file_size) return res;

    const std::uint32_t first_cmap_data = read_le<std::uint32_t>(data + hdr_size + 0x18);
    if (first_cmap_data < 8u || first_cmap_data >= file_size) return res;
    res.matched_bffnt = true;
    if (!swap_ab_xy) return res;

    // Collect every valid CMAP block header offset with a hop guard to prevent malformed loops.
    std::vector<std::size_t> cmaps;
    std::size_t cur_data = first_cmap_data;
    for (int hop = 0; hop < 64 && cur_data >= 8u && cur_data < file_size; ++hop) {
        const std::size_t blk = cur_data - 8u;
        const std::size_t min_hdr = (version >= 0x04000000u) ? 0x18u : 0x14u;
        if (blk + min_hdr > file_size || std::memcmp(data + blk, "CMAP", 4) != 0) break;
        cmaps.push_back(blk);
        const std::size_t next_field = blk + ((version >= 0x04000000u) ? 0x14u : 0x10u);
        cur_data = read_le<std::uint32_t>(data + next_field);
        if (cur_data == 0u) break;
    }

    auto find_any = [&](std::uint32_t cp, std::size_t& out_off) -> bool {
        for (std::size_t blk : cmaps)
            if (find_in_cmap(data, file_size, blk, version, cp, out_off)) return true;
        return false;
    };

    static constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 4> kSwapPairs = {{
        {0xE0A0u, 0xE0A1u},  // A <-> B filled
        {0xE0A2u, 0xE0A3u},  // X <-> Y filled
        {0xE0E0u, 0xE0E1u},  // A <-> B outline
        {0xE0E2u, 0xE0E3u},  // X <-> Y outline
    }};
    for (const auto& [cp_a, cp_b] : kSwapPairs) {
        std::size_t off_a = 0, off_b = 0;
        if (find_any(cp_a, off_a) && find_any(cp_b, off_b) && off_a != off_b) {
            const std::uint16_t ga = read_le<std::uint16_t>(data + off_a);
            const std::uint16_t gb = read_le<std::uint16_t>(data + off_b);
            write_le<std::uint16_t>(data + off_a, gb);
            write_le<std::uint16_t>(data + off_b, ga);
            ++res.pairs_swapped;
        }
    }
    return res;
}

bool should_swap_in_game_face_icons(ControllerStyle pref, bool vr_active, bool xinput_connected) {
    (void)resolve_controller_style(pref, vr_active, xinput_connected);
    if (const char* env = std::getenv("ARMSVR_ICON_SWAP"); env && env[0] == '1') return true;
    return false;
}

}  // namespace armsvr

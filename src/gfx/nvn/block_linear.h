#pragma once
// Maxwell / Tegra X1 block-linear texture layout (what NVN uses for every non-linear texture, and what the
// game's packaged/BNTX texel data is baked in).
//  - A GOB is 64 bytes x 8 rows (512 bytes); inside it bytes follow a fixed 16-byte-sector swizzle.
//  - GOBs are stacked vertically in blocks of `block_height` GOBs (1..32, a power of two); blocks run left to
//    right, then down.
//  - Each mip level has its own block height (shrunk for small levels) and starts where the previous ends;
//    array layers repeat the whole mip chain at a stride aligned to the level-0 block.
// Rule for the block height, as NVN picks it: the largest power of two <= 16 GOBs that the level still fills
// (shortcut: depth blocks of 3D textures are treated as 1; check against a 3D texture when one shows up).
#include <cstddef>
#include <cstdint>
#include <vector>

namespace armsvr::nvn {

struct SurfaceDesc {
    std::uint32_t width = 1, height = 1;   // texels
    std::uint32_t layers = 1;              // array layers, cube faces or 3D depth slices
    std::uint32_t levels = 1;
    std::uint32_t bytes_per_block = 4;     // bytes per texel, or per compressed block
    std::uint32_t block_dim = 1;           // 1 for plain formats, 4 for BCn
    std::uint32_t block_height_log2 = 0;   // from NVNpackagedTextureLayout (layout[0] & 7) when has_block_height is true
    bool has_block_height = false;
};
struct LevelLayout {
    std::uint64_t offset = 0, size = 0;    // inside one layer
    std::uint32_t width_blocks = 0, height_blocks = 0, block_height = 1;  // block_height in GOBs
};
struct SurfaceLayout {
    std::vector<LevelLayout> levels;
    std::uint64_t layer_stride = 0, total = 0;
};

constexpr std::uint32_t kGobWidth = 64, kGobHeight = 8, kGobSize = 512;

std::uint32_t block_height_for(std::uint32_t height_blocks);  // in GOBs
SurfaceLayout block_linear_layout(const SurfaceDesc& d);

// Byte offset of (x_bytes, y) in a block-linear surface whose rows are `width_bytes` wide.
std::uint64_t block_linear_offset(std::uint32_t x_bytes, std::uint32_t y, std::uint32_t width_bytes, std::uint32_t block_height);

// One level: block-linear `src` (at least the level's size) -> linear `dst` (width_bytes * rows bytes, tightly packed).
void deswizzle(const std::uint8_t* src, std::size_t src_size, std::uint8_t* dst, std::uint32_t width_bytes, std::uint32_t rows,
               std::uint32_t block_height);
void swizzle(const std::uint8_t* src, std::uint8_t* dst, std::size_t dst_size, std::uint32_t width_bytes, std::uint32_t rows,
             std::uint32_t block_height);  // the inverse, for tests

}  // namespace armsvr::nvn

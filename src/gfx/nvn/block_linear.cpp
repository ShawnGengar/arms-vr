#include "gfx/nvn/block_linear.h"

#include <algorithm>
#include <cstring>

namespace armsvr::nvn {
namespace {
std::uint32_t div_up(std::uint32_t a, std::uint32_t b) { return (a + b - 1) / b; }
// Offset of a byte inside its GOB: 4 sectors of 16 bytes per 64x2 strip, two 32-byte halves per row pair.
std::uint32_t gob_offset(std::uint32_t x, std::uint32_t y) {
    return ((x % 64) / 32) * 256 + ((y % 8) / 2) * 64 + ((x % 32) / 16) * 32 + (y % 2) * 16 + (x % 16);
}
}  // namespace

std::uint32_t block_height_for(std::uint32_t height_blocks) {
    std::uint32_t gobs = div_up(height_blocks, kGobHeight), bh = 1;
    while (bh < 16 && bh < gobs) bh <<= 1;
    // Tegra X1 halves block height when at least a quarter of the top block is unused.
    if (bh > 1 && 3u * height_blocks <= 16u * bh) bh >>= 1;
    return bh;
}

SurfaceLayout block_linear_layout(const SurfaceDesc& d) {
    SurfaceLayout out;
    const std::uint32_t bh0 = d.has_block_height
                                  ? (1u << std::min<std::uint32_t>(d.block_height_log2, 5u))
                                  : block_height_for(div_up(std::max(1u, d.height), d.block_dim));
    std::uint64_t off = 0;
    for (std::uint32_t l = 0; l < std::max(1u, d.levels); ++l) {
        LevelLayout lv;
        lv.width_blocks = div_up(std::max(1u, d.width >> l), d.block_dim);
        lv.height_blocks = div_up(std::max(1u, d.height >> l), d.block_dim);
        std::uint32_t bh = bh0;
        while (bh > 1 && (bh >> 1) * kGobHeight >= lv.height_blocks) bh >>= 1;
        lv.block_height = bh;
        const std::uint64_t gobs_x = div_up(lv.width_blocks * d.bytes_per_block, kGobWidth);
        const std::uint64_t blocks_y = div_up(lv.height_blocks, kGobHeight * lv.block_height);
        lv.offset = off;
        lv.size = gobs_x * blocks_y * lv.block_height * kGobSize;
        off += lv.size;
        out.levels.push_back(lv);
    }
    const std::uint64_t align = std::uint64_t(kGobSize) * bh0;  // layers start on a level-0 block
    out.layer_stride = std::max(1u, d.layers) > 1 ? (off + align - 1) / align * align : off;
    out.total = out.layer_stride * std::max(1u, d.layers);
    return out;
}

std::uint64_t block_linear_offset(std::uint32_t x, std::uint32_t y, std::uint32_t width_bytes, std::uint32_t block_height) {
    const std::uint64_t gobs_x = div_up(width_bytes, kGobWidth);
    const std::uint64_t block_rows = kGobHeight * block_height;  // texel rows per block
    const std::uint64_t block = (y / block_rows) * gobs_x + x / kGobWidth;
    const std::uint64_t gob_in_block = (y % block_rows) / kGobHeight;
    return (block * block_height + gob_in_block) * kGobSize + gob_offset(x, y);
}

void deswizzle(const std::uint8_t* src, std::size_t src_size, std::uint8_t* dst, std::uint32_t width_bytes, std::uint32_t rows,
               std::uint32_t block_height) {
    for (std::uint32_t y = 0; y < rows; ++y)
        for (std::uint32_t x = 0; x < width_bytes; x += 16) {  // a 16-byte sector is contiguous on both sides
            const std::uint64_t o = block_linear_offset(x, y, width_bytes, block_height);
            const std::uint32_t n = std::min(16u, width_bytes - x);
            std::uint8_t* d = dst + std::uint64_t(y) * width_bytes + x;
            if (o + n <= src_size) std::memcpy(d, src + o, n);
            else std::memset(d, 0, n);
        }
}

void swizzle(const std::uint8_t* src, std::uint8_t* dst, std::size_t dst_size, std::uint32_t width_bytes, std::uint32_t rows,
             std::uint32_t block_height) {
    for (std::uint32_t y = 0; y < rows; ++y)
        for (std::uint32_t x = 0; x < width_bytes; x += 16) {
            const std::uint64_t o = block_linear_offset(x, y, width_bytes, block_height);
            const std::uint32_t n = std::min(16u, width_bytes - x);
            if (o + n <= dst_size) std::memcpy(dst + o, src + std::uint64_t(y) * width_bytes + x, n);
        }
}

}  // namespace armsvr::nvn

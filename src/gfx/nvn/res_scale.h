#pragma once
// Pure math/predicate helpers for NVN internal resolution scaling and sampler anisotropy override.
// Kept free of Vulkan/Win32 headers so unit tests exercise them directly.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace armsvr::nvn {

inline bool is_scalable_render_target(std::uint32_t target, std::uint32_t width, std::uint32_t height,
                                       bool compressed, bool packaged, bool has_packaged_layout,
                                       std::uint32_t stride, bool cpu_uploaded, bool integer_format = false) {
    if (target != 1 /* kTarget2D */) return false;
    if (compressed || packaged || has_packaged_layout || stride != 0 || cpu_uploaded || integer_format) return false;
    if (width < 320 || height < 180) return false;
    // Power-of-two on both axes (shadow maps and cascade atlases such as 2048x1024, env/IBL captures, LUTs, UI atlases).
    if ((width & (width - 1)) == 0 && (height & (height - 1)) == 0) return false;
    // Screen-space targets of the game are 16:9 (1920x1080, 1872x1053, 1600x900, 960x540, 1920x1088...): aspect in [1.6, 1.9].
    const std::uint64_t w10 = std::uint64_t(width) * 10u;
    if (w10 < std::uint64_t(height) * 16u || w10 > std::uint64_t(height) * 19u) return false;
    return true;
}

// Number of mip levels a texture really has: the requested count, clamped to the full chain of its largest axis.
inline std::uint32_t texture_mip_count(std::uint32_t levels, std::uint32_t w, std::uint32_t h, std::uint32_t d) {
    const std::uint32_t md = std::max({1u, w, h, d});
    std::uint32_t full = 0;
    for (std::uint32_t v = md; v; v >>= 1) ++full;
    return std::max(1u, std::min(std::max(1u, levels), full));
}

// Number of array layers (cube faces included) of an NVN texture target: 3 = 1DArray, 4 = 2DArray, 8 = Cube, 9 = CubeArray.
inline std::uint32_t texture_layer_count(std::uint32_t target, std::uint32_t depth) {
    const std::uint32_t dd = std::max(1u, depth);
    if (target == 8u) return 6u;
    if (target == 9u) return 6u * std::max(1u, dd / 6u);
    if (target == 3u || target == 4u) return dd;
    return 1u;
}

inline std::uint32_t scale_dimension(std::uint32_t dim, std::uint32_t scale_num, std::uint32_t max_dim = 16384) {
    if (scale_num <= 2u) return std::max<std::uint32_t>(1u, dim);
    const std::uint64_t scaled = (static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, dim)) * scale_num + 1u) / 2u;
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(scaled, 1u, std::max<std::uint32_t>(1u, max_dim)));
}

// Quarter-step resolution scaler: scale_q = 4 (1.0x), 5 (1.25x = 2400x1350), 6 (1.5x = 2880x1620), 8 (2.0x = 3840x2160).
inline std::uint32_t scale_dimension_q(std::uint32_t dim, std::uint32_t scale_q, std::uint32_t max_dim = 16384) {
    if (scale_q <= 4u) return std::max<std::uint32_t>(1u, dim);
    const std::uint64_t scaled = (static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, dim)) * scale_q + 2u) / 4u;
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(scaled, 1u, std::max<std::uint32_t>(1u, max_dim)));
}

struct ScissorRect {
    std::int32_t x = 0;
    std::int32_t y = 0;
    std::uint32_t w = 0;
    std::uint32_t h = 0;
};

inline ScissorRect scale_scissor_rect(std::int32_t sx, std::int32_t sy, std::int32_t sw, std::int32_t sh,
                                      std::uint32_t logical_w, std::uint32_t logical_h,
                                      std::uint32_t phys_w, std::uint32_t phys_h, bool lower_left_origin) {
    if (logical_w == 0 || logical_h == 0 || phys_w == 0 || phys_h == 0) return {};
    const std::int32_t lw = static_cast<std::int32_t>(logical_w);
    const std::int32_t lh = static_cast<std::int32_t>(logical_h);
    const std::int32_t pw = static_cast<std::int32_t>(phys_w);
    const std::int32_t ph = static_cast<std::int32_t>(phys_h);

    const std::int32_t cw = std::max<std::int32_t>(0, sw);
    const std::int32_t ch = std::max<std::int32_t>(0, sh);
    const std::int32_t ly_raw = lower_left_origin ? (lh - (sy + ch)) : sy;

    const std::int32_t lx0 = std::clamp(sx, 0, lw);
    const std::int32_t ly0 = std::clamp(ly_raw, 0, lh);
    const std::int32_t lx1 = std::clamp(sx + cw, lx0, lw);
    const std::int32_t ly1 = std::clamp(ly_raw + ch, ly0, lh);

    if (phys_w == logical_w && phys_h == logical_h) {
        return {lx0, ly0, static_cast<std::uint32_t>(lx1 - lx0), static_cast<std::uint32_t>(ly1 - ly0)};
    }

    const double sx_scale = static_cast<double>(phys_w) / static_cast<double>(logical_w);
    const double sy_scale = static_cast<double>(phys_h) / static_cast<double>(logical_h);
    const std::int32_t px0 = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(lx0 * sx_scale)), 0, pw);
    const std::int32_t py0 = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(ly0 * sy_scale)), 0, ph);
    const std::int32_t px1 = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(lx1 * sx_scale)), px0, pw);
    const std::int32_t py1 = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(ly1 * sy_scale)), py0, ph);
    return {px0, py0, static_cast<std::uint32_t>(px1 - px0), static_cast<std::uint32_t>(py1 - py0)};
}

struct ScaledRect2D {
    std::int32_t x0 = 0;
    std::int32_t y0 = 0;
    std::int32_t x1 = 0;
    std::int32_t y1 = 0;
};

inline ScaledRect2D scale_region_2d(std::int32_t rx, std::int32_t ry, std::int32_t rw, std::int32_t rh,
                                    std::uint32_t logical_w, std::uint32_t logical_h,
                                    std::uint32_t phys_w, std::uint32_t phys_h) {
    if (logical_w == 0 || logical_h == 0 || phys_w == 0 || phys_h == 0 || rw <= 0 || rh <= 0) return {};
    const std::int32_t lw = static_cast<std::int32_t>(logical_w);
    const std::int32_t lh = static_cast<std::int32_t>(logical_h);
    const std::int32_t pw = static_cast<std::int32_t>(phys_w);
    const std::int32_t ph = static_cast<std::int32_t>(phys_h);

    const std::int32_t lx0 = std::clamp(rx, 0, lw);
    const std::int32_t ly0 = std::clamp(ry, 0, lh);
    const std::int32_t lx1 = std::clamp(rx + rw, lx0, lw);
    const std::int32_t ly1 = std::clamp(ry + rh, ly0, lh);
    if (lx1 <= lx0 || ly1 <= ly0) return {};

    if (phys_w == logical_w && phys_h == logical_h) return {lx0, ly0, lx1, ly1};

    const double sx_scale = static_cast<double>(phys_w) / static_cast<double>(logical_w);
    const double sy_scale = static_cast<double>(phys_h) / static_cast<double>(logical_h);
    std::int32_t px0 = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(lx0 * sx_scale)), 0, pw);
    std::int32_t py0 = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(ly0 * sy_scale)), 0, ph);
    std::int32_t px1 = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(lx1 * sx_scale)), px0, pw);
    std::int32_t py1 = std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(ly1 * sy_scale)), py0, ph);
    if (px1 <= px0) {
        if (px0 < pw) px1 = px0 + 1;
        else px0 = std::max<std::int32_t>(0, px1 - 1);
    }
    if (py1 <= py0) {
        if (py0 < ph) py1 = py0 + 1;
        else py0 = std::max<std::int32_t>(0, py1 - 1);
    }
    return {px0, py0, px1, py1};
}

inline bool should_override_anisotropy(std::uint32_t min_filter, std::uint32_t mag_filter,
                                       float min_lod, float max_lod, std::uint32_t compare_mode) {
    return (min_filter == 3u || min_filter == 5u) && mag_filter == 1u && compare_mode == 0u && max_lod > min_lod;
}

}  // namespace armsvr::nvn
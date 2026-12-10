// Host-only pieces of the graphics shim: the Maxwell block-linear layout and the Maxwell instruction classifier.
#include <cstdint>
#include <vector>

#include "gfx/nvn/block_linear.h"
#include "gfx/nvn/frame_ring.h"
#include "gfx/nvn/res_scale.h"
#include "gfx/shader/maxwell_decode.h"
#include "gfx/shader/maxwell_to_spirv.h"
#include "gfx/vk/hud_pacer.h"
#include "gfx/vk/present_shaders_spv.h"
#include "gfx/vk/vk_context.h"
#include <cmath>
#include <cstring>
#include "tests/check.h"

using namespace armsvr;

int main() {
    using namespace nvn;
    // GOB swizzle: 16-byte sectors, row pairs, 32-byte halves.
    CHECK(block_linear_offset(0, 0, 64, 1) == 0);
    CHECK(block_linear_offset(15, 0, 64, 1) == 15);
    CHECK(block_linear_offset(16, 0, 64, 1) == 32);
    CHECK(block_linear_offset(0, 1, 64, 1) == 16);
    CHECK(block_linear_offset(0, 2, 64, 1) == 64);
    CHECK(block_linear_offset(32, 0, 64, 1) == 256);
    CHECK(block_linear_offset(0, 8, 64, 1) == 512);   // next GOB down, block height 1
    CHECK(block_linear_offset(64, 0, 128, 2) == 1024);  // next block right: 2 GOBs per block
    CHECK(block_linear_offset(0, 8, 128, 2) == 512);    // second GOB of the first block

    // Block height picks: 16 GOBs for tall levels, down to 1 for an 8-row level,
    // halving when 3 * height_blocks <= 16 * bh (Tegra X1 shrink threshold).
    CHECK(block_height_for(1080) == 16);
    CHECK(block_height_for(87) == 16);
    CHECK(block_height_for(80) == 8);
    CHECK(block_height_for(64) == 8);
    CHECK(block_height_for(43) == 8);
    CHECK(block_height_for(40) == 4);
    CHECK(block_height_for(22) == 4);
    CHECK(block_height_for(20) == 2);
    CHECK(block_height_for(16) == 2);
    CHECK(block_height_for(11) == 2);
    CHECK(block_height_for(10) == 1);
    CHECK(block_height_for(8) == 1);
    CHECK(block_height_for(1) == 1);

    // Layout of a 256x256 RGBA8 texture with 3 levels: level 0 = 1024 bytes x 256 rows, 16 GOBs per block.
    SurfaceDesc d{256, 256, 1, 3, 4, 1};
    const SurfaceLayout l = block_linear_layout(d);
    CHECK(l.levels.size() == 3);
    CHECK(l.levels[0].size == 256ull * 1024);
    CHECK(l.levels[1].offset == 256ull * 1024);
    CHECK(l.levels[1].block_height == 16);  // 128 rows = 16 GOBs
    CHECK(l.levels[2].block_height == 8);   // 64 rows = 8 GOBs
    // BC1 512x512: 128x128 blocks of 8 bytes = 1024 bytes x 128 rows.
    const SurfaceLayout bc = block_linear_layout({512, 512, 1, 1, 8, 4});
    CHECK(bc.levels[0].width_blocks == 128 && bc.levels[0].height_blocks == 128);
    CHECK(bc.total == 1024ull * 128);

    // Explicit packaged block_height_log2 matching observed BNTX surfaces (mip shrinking + small BCn round-trip).
    {
        const SurfaceLayout bntx_80 = block_linear_layout({80, 80, 1, 1, 8, 4, 1, true});
        CHECK(bntx_80.levels[0].block_height == 2 && bntx_80.total == 6144);
        std::vector<std::uint8_t> lin(20 * 8 * 20), swz_buf(6144), back_buf(20 * 8 * 20);
        for (std::size_t i = 0; i < lin.size(); ++i) lin[i] = static_cast<std::uint8_t>((i * 13 + 7) & 0xff);
        swizzle(lin.data(), swz_buf.data(), swz_buf.size(), 20 * 8, 20, bntx_80.levels[0].block_height);
        deswizzle(swz_buf.data(), swz_buf.size(), back_buf.data(), 20 * 8, 20, bntx_80.levels[0].block_height);
        CHECK(back_buf == lin);

        const SurfaceLayout bntx_bc4 = block_linear_layout({256, 128, 1, 9, 8, 4, 2, true});
        CHECK(bntx_bc4.total == 24576);
        CHECK(bntx_bc4.levels[0].block_height == 4 && bntx_bc4.levels[1].block_height == 2 && bntx_bc4.levels[2].block_height == 1);

        const SurfaceLayout bntx_bc5 = block_linear_layout({256, 128, 1, 9, 16, 4, 2, true});
        CHECK(bntx_bc5.total == 46592);
        CHECK(bntx_bc5.levels[0].block_height == 4 && bntx_bc5.levels[1].block_height == 2 && bntx_bc5.levels[2].block_height == 1);
    }

    // Round trip on an odd size (not a whole number of GOBs).
    const std::uint32_t wb = 200 * 4, rows = 37, bh = block_height_for(rows);
    std::vector<std::uint8_t> linear(wb * rows), tiled(4u << 20), back(wb * rows);
    for (std::size_t i = 0; i < linear.size(); ++i) linear[i] = static_cast<std::uint8_t>(i * 7 + i / 251);
    swizzle(linear.data(), tiled.data(), tiled.size(), wb, rows, bh);
    deswizzle(tiled.data(), tiled.size(), back.data(), wb, rows, bh);
    CHECK(back == linear);

    // Maxwell instruction classes on known encodings.
    using namespace shader;
    CHECK(classify(0xE30000000007000Full).name == std::string_view("EXIT"));
    CHECK(classify(0xE2400FFFFF87000Full).name == std::string_view("BRA"));
    CHECK(classify(0x50B0000000070F00ull).name == std::string_view("NOP"));
    CHECK(is_sched_slot(0) && !is_sched_slot(1) && !is_sched_slot(3) && is_sched_slot(4));  // 1 scheduling word + 3 instructions

    // Translator on a hand-assembled pass-through vertex program: ALD R0..R3 = a[0x80]; AST a[0x70] = R0..R3; EXIT.
    {
        std::vector<std::uint8_t> prog(0x30 + 0x50 + 8 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x61;  // NVN header magic; SPH type 1 (vertex), version 3
        std::memcpy(prog.data(), &magic, 4);
        std::memcpy(prog.data() + 0x30, &sph0, 4);
        const std::uint64_t pt = 7ull << 16, rz = 0xffull << 8, four = 3ull << 47;
        const std::uint64_t words[8] = {0,
                                        0xefd8000000000000ull | four | (0x80ull << 20) | rz | pt,  // ALD R0, a[0x80], 4
                                        0xeff0000000000000ull | four | (0x70ull << 20) | rz | pt,  // AST a[0x70], R0, 4
                                        0xe30000000007000full,                                     // EXIT
                                        0,
                                        0xe2400fffff87000full,  // BRA self (end pad)
                                        0, 0};
        std::memcpy(prog.data() + 0x80, words, sizeof words);
        armsvr::shader::TranslateOptions opt;
        std::vector<std::uint32_t> spv;
        armsvr::shader::ShaderIO io;
        CHECK(armsvr::shader::translate(prog.data(), prog.size(), opt, spv, io));
        CHECK(spv.size() > 50 && spv[0] == 0x07230203u);
        CHECK(io.instructions == 2 && io.unsupported == 0 && io.inputs == 1);
    }

    // Classifier & translator checks: TXQ vs TMML, zero NOP, sched-slot BRA target, FragDepth, PointSize, and texture ops.
    CHECK(classify(0xdf48008180470204ull).name == std::string_view("TXQ"));
    CHECK(classify(0xdf600000a0670804ull).name == std::string_view("TMML"));
    CHECK(classify(0ull).name == std::string_view("NOP"));
    {
        auto make_prog = [](std::uint32_t sph0, std::uint32_t sph18, std::uint32_t sph19,
                            std::initializer_list<std::uint64_t> words) {
            std::vector<std::uint8_t> buf(0x80 + words.size() * 8, 0);
            const std::uint32_t magic = 0x12345678;
            std::memcpy(buf.data(), &magic, 4);
            std::memcpy(buf.data() + 0x30, &sph0, 4);
            std::memcpy(buf.data() + 0x30 + 18 * 4, &sph18, 4);
            std::memcpy(buf.data() + 0x30 + 19 * 4, &sph19, 4);
            std::size_t off = 0x80;
            for (std::uint64_t w : words) {
                std::memcpy(buf.data() + off, &w, 8);
                off += 8;
            }
            return buf;
        };
        auto has_exec_mode = [](const std::vector<std::uint32_t>& spv, std::uint32_t mode) {
            for (std::size_t i = 5; i < spv.size();) {
                const std::uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFF;
                if (wc == 0) break;
                if (op == 16 && wc >= 3 && spv[i + 2] == mode) return true;
                i += wc;
            }
            return false;
        };
        auto has_builtin = [](const std::vector<std::uint32_t>& spv, std::uint32_t b) {
            for (std::size_t i = 5; i < spv.size();) {
                const std::uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFF;
                if (wc == 0) break;
                if (op == 71 && wc >= 4 && spv[i + 2] == 11 && spv[i + 3] == b) return true;
                i += wc;
            }
            return false;
        };
        auto has_cap = [](const std::vector<std::uint32_t>& spv, std::uint32_t cap) {
            for (std::size_t i = 5; i < spv.size();) {
                const std::uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFF;
                if (wc == 0) break;
                if (op == 17 && wc >= 2 && spv[i + 1] == cap) return true;
                i += wc;
            }
            return false;
        };

        // 1) Sched-slot BRA self after EXIT (at word 5, -16 bytes targets sched slot 4 -> skips to 5) + trailing zeros
        const auto brap = make_prog(0x61, 0, 0,
                                    {0, 0x50b0000000070f00ull, 0xe30000000007000full, 0x50b0000000070f00ull,
                                     0, 0xe2400fffff07000full, 0, 0});
        std::vector<std::uint32_t> spv;
        ShaderIO io;
        TranslateOptions opt;
        opt.write_point_size = true;
        CHECK(translate(brap.data(), brap.size(), opt, spv, io));
        CHECK(io.unsupported == 0 && has_builtin(spv, 1 /* PointSize */));

        // 2) Fragment shader with FragDepth -> OpExecutionMode DepthReplacing (12) + TEX/TEXS(10,12)/TLD4S/TXQ/TMML
        const auto fragp = make_prog(0x62, 0xf, 2,
                                     {0,
                                      0xc0380082aff70000ull,  // TEX 2D slot 0
                                      0xc03800a7cff70004ull,  // TEX 3D slot 1 (tid=10 -> slot 1, dim=4)
                                      0xd94200c020800608ull,  // TEXS info=10 (3D) slot 2 (tid=12 -> slot 2)
                                      0,
                                      0xd98200e02057060cull,  // TEXS info=12 (Cube) slot 3 (tid=14 -> slot 3)
                                      0xdf00010000c70b10ull,  // TLD4S slot 4 (tid=16 -> slot 4)
                                      0xdf48012180470214ull,  // TXQ slot 5 (tid=18 -> slot 5)
                                      0,
                                      0xdf600140a0670818ull,  // TMML slot 6 (tid=20 -> slot 6)
                                      0xc03a0167fff7001cull,  // TEX CubeArray slot 7 (tid=22 -> slot 7, dim=7)
                                      0xe30000000007000full,  // EXIT
                                      0, 0});
        TranslateOptions fopt;
        fopt.stage = Stage::Fragment;
        CHECK(translate(fragp.data(), fragp.size(), fopt, spv, io));
        CHECK(io.unsupported == 0 && io.tex_slots == 0xffu);
        CHECK(io.tex_dim[0] == TexDim::Tex2D && io.tex_dim[1] == TexDim::Tex3D && io.tex_dim[2] == TexDim::Tex3D);
        CHECK(io.tex_dim[3] == TexDim::Cube && io.tex_dim[4] == TexDim::Tex2D && io.tex_dim[5] == TexDim::Tex2D &&
              io.tex_dim[6] == TexDim::Tex2D && io.tex_dim[7] == TexDim::CubeArray);
        CHECK(has_exec_mode(spv, 12 /* DepthReplacing */));
        CHECK(has_cap(spv, 50) && !has_cap(spv, 44));
        CHECK(has_cap(spv, 45) && !has_cap(spv, 22));

        // 3) Vertex shader TXQ + TMML
        const auto vs_texq = make_prog(0x61, 0, 0, {0, 0xdf4a008180470100ull, 0xdf6000a0a0670804ull, 0xe30000000007000full, 0, 0});
        CHECK(translate(vs_texq.data(), vs_texq.size(), opt, spv, io));
        CHECK(io.unsupported == 0 && io.tex_slots == 0x3u);
        CHECK(has_cap(spv, 50) && !has_cap(spv, 44));
    }

    // Classifier & translator checks for 3D title/render-pass instructions (PSETP/PSET/CSETP/IMNMX/IADD3/XMAD_CR/XMAD CBCC/I2I_C/TLD4/LDL/STL/LDC + loop cap).
    CHECK(classify(0x5090000000070000ull).name == std::string_view("PSETP"));
    CHECK(classify(0x5088000000070000ull).name == std::string_view("PSET"));
    CHECK(classify(0x50a0000000070000ull).name == std::string_view("CSETP"));
    CHECK(classify(0x5c20000000070000ull).name == std::string_view("IMNMX_R"));
    CHECK(classify(0x5cc0000000070000ull).name == std::string_view("IADD3_R"));
    CHECK(classify(0x4e00000000070000ull).name == std::string_view("XMAD_CR"));
    CHECK(classify(0x4f10000000070000ull).name == std::string_view("XMAD_CR"));
    CHECK(classify(0x4ce0000000070000ull).name == std::string_view("I2I_C"));
    CHECK(classify(0xc838000000070000ull).name == std::string_view("TLD4"));
    CHECK(classify(0xef40000000070000ull).name == std::string_view("LDL"));
    CHECK(classify(0xef50000000070000ull).name == std::string_view("STL"));
    {
        std::vector<std::uint8_t> prog(0x80 + 25 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x61;
        std::memcpy(prog.data(), &magic, 4);
        std::memcpy(prog.data() + 0x30, &sph0, 4);
        const std::uint64_t words[] = {
            0,
            0x0100000000470000ull,  // MOV32I R0, 4
            0x4ce0800800073a01ull,  // I2I.S32.S32.CC R1, c[2][0]
            0x50a0038000070507ull,  // CSETP P0, PT, NE, PT
            0,
            0x50900380e007700full,  // PSETP P1, PT, PT, AND, PT
            0x50880380e0077002ull,  // PSET R2, PT, PT
            0x5c20038000070103ull,  // IMNMX R3, R1, R0, PT
            0,
            0x5cc0018000270104ull,  // IADD3 R4, R1, R2, R3
            0x4e00018800070105ull,  // XMAD R5, R1, c[2][0], R3
            0x4f10018800070106ull,  // XMAD.MRG.HB R6, R1, c[2][0], R3
            0,
            0x5b30021000670507ull,  // XMAD.PSL.CBCC R7, R5, R6, R4
            0xef54000000070007ull,  // STL [R0], R7
            0xef44000000070008ull,  // LDL R8, [R0]
            0,
            0xef94002fff070009ull,  // LDC R9, c[2][R0-16]
            0xe2400fffff00000full,  // @P0 BRA -16 (loop back to word 17 -> emits loop cap)
            0xeff000000707ff09ull,  // AST a[0x70], R9
            0,
            0xe30000000007000full,  // EXIT
            0xe2400fffff87000full,  // BRA self
            0,
            0,
        };
        std::memcpy(prog.data() + 0x80, words, sizeof words);
        TranslateOptions opt;
        std::vector<std::uint32_t> spv;
        ShaderIO io;
        CHECK(translate(prog.data(), prog.size(), opt, spv, io));
        CHECK(spv.size() > 50 && spv[0] == 0x07230203u && io.unsupported == 0);
        // Verify dynamic LDC offset masking (0xfff = 4095) and loop iteration cap (65536) constants are present.
        bool has_4095 = false, has_65536 = false;
        for (std::uint32_t w : spv) {
            if (w == 4095u) has_4095 = true;
            if (w == 65536u) has_65536 = true;
        }
        CHECK(has_4095 && has_65536);
    }

    // Vertex input type handling: sint_inputs (ivec4 + OpBitcast), uscaled_inputs (uvec4 + OpConvertUToF),
    // and sscaled_inputs (ivec4 + OpConvertSToF).
    {
        std::vector<std::uint8_t> prog(0x80 + 8 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x61;
        std::memcpy(prog.data(), &magic, 4);
        std::memcpy(prog.data() + 0x30, &sph0, 4);
        // ALD R1, a[0x80] (loc 0); ALD R2, a[0x90] (loc 1); ALD R3, a[0xA0] (loc 2); AST a[0x70], R1; EXIT; BRA self.
        // ALD encoding: 0xefd0000000070000 | (addr << 20) | dst_reg (sched slot at word 0 & 4).
        const std::uint64_t words[] = {
            0,
            0xefd800000007ff01ull | (0x80ull << 20),  // ALD R1, a[0x80]
            0xefd800000007ff02ull | (0x90ull << 20),  // ALD R2, a[0x90]
            0xefd800000007ff03ull | (0xa0ull << 20),  // ALD R3, a[0xa0]
            0,
            0xeff000000707ff01ull,                    // AST a[0x70], R1
            0xe30000000007000full,                    // EXIT
            0xe2400fffff87000full,                    // BRA self
        };
        std::memcpy(prog.data() + 0x80, words, sizeof words);
        TranslateOptions opt;
        opt.sint_inputs = 1u << 0;
        opt.uscaled_inputs = 1u << 1;
        opt.sscaled_inputs = 1u << 2;
        std::vector<std::uint32_t> spv;
        ShaderIO io;
        CHECK(translate(prog.data(), prog.size(), opt, spv, io));
        CHECK(io.unsupported == 0 && io.inputs == 0x7u);
        bool has_utof = false, has_stof = false;
        for (std::size_t i = 5; i < spv.size();) {
            const std::uint32_t w = spv[i];
            const std::uint16_t wc = static_cast<std::uint16_t>(w >> 16);
            const std::uint16_t op = static_cast<std::uint16_t>(w & 0xffffu);
            if (op == 112) has_utof = true;  // OpConvertUToF
            if (op == 111) has_stof = true;  // OpConvertSToF
            if (wc == 0) break;
            i += wc;
        }
        CHECK(has_utof && has_stof);
    }

    // LDG PhysicalStorageBuffer64 guard accepts desktop BDAs with hi == 0 and lo >= 0x100000 while rejecting null and synthetic 0x5... VAs.
    {
        std::vector<std::uint8_t> prog(0x80 + 8 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x61;
        std::memcpy(prog.data(), &magic, 4);
        std::memcpy(prog.data() + 0x30, &sph0, 4);
        const std::uint64_t words[] = {
            0,
            0xefd800000007ff02ull | (0x80ull << 20),  // ALD R2, a[0x80]
            0xefd800000007ff03ull | (0x84ull << 20),  // ALD R3, a[0x84]
            0xeed4000000070201ull,                    // LDG.E R1, [R2] (size=4 at [50:48])
            0,
            0xeff000000707ff01ull,                    // AST a[0x70], R1
            0xe30000000007000full,                    // EXIT
            0xe2400fffff87000full,                    // BRA self
        };
        std::memcpy(prog.data() + 0x80, words, sizeof words);
        TranslateOptions opt;
        std::vector<std::uint32_t> spv;
        ShaderIO io;
        CHECK(translate(prog.data(), prog.size(), opt, spv, io));
        CHECK(io.unsupported == 0);
        bool has_or = false, has_uge = false, has_floor = false;
        for (std::uint32_t w : spv)
            if (w == 0x100000u) has_floor = true;
        for (std::size_t i = 5; i < spv.size();) {
            const std::uint32_t w = spv[i];
            const std::uint16_t wc = static_cast<std::uint16_t>(w >> 16);
            const std::uint16_t op = static_cast<std::uint16_t>(w & 0xffffu);
            if (op == 166) has_or = true;   // OpLogicalOr
            if (op == 174) has_uge = true;  // OpUGreaterThanEqual
            if (wc == 0) break;
            i += wc;
        }
        CHECK(has_or && has_uge && has_floor);
    }

    // F2F_IMM / F2I_IMM decode float immediate (imm20_float) rather than unshifted imm20_int.
    {
        std::vector<std::uint8_t> prog(0x80 + 8 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x61;
        std::memcpy(prog.data(), &magic, 4);
        std::memcpy(prog.data() + 0x30, &sph0, 4);
        const std::uint64_t words[8] = {
            0,
            (0x38a8ULL << 48) | (1ULL << 42) | (0x3f800ULL << 20) | (7ULL << 16),  // F2F.TRUNC/ROUND R0, 1.0f
            0xe30000000007000full,                                               // EXIT
            0xe2400fffff87000full,                                               // BRA self
            0, 0, 0, 0,
        };
        std::memcpy(prog.data() + 0x80, words, sizeof words);
        TranslateOptions opt;
        std::vector<std::uint32_t> spv;
        ShaderIO io;
        CHECK(translate(prog.data(), prog.size(), opt, spv, io));
        CHECK(io.unsupported == 0);
        bool has_one_f = false;
        for (std::uint32_t w : spv)
            if (w == 0x3f800000u) has_one_f = true;
        CHECK(has_one_f);
    }

    // Fragment NaN/Inf/HDR sanitization: MUFU (LG2/EX2/RCP/RSQ), FMUL.SAT, FMNMX, and fragment output clamp [-65000, 65000].
    {
        std::vector<std::uint8_t> prog(0x80 + 16 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x62, sph18 = 0xfu, sph19 = 2u;  // Fragment + rgba0 + FragDepth
        std::memcpy(prog.data(), &magic, 4);
        std::memcpy(prog.data() + 0x30, &sph0, 4);
        std::memcpy(prog.data() + 0x30 + 18 * 4, &sph18, 4);
        std::memcpy(prog.data() + 0x30 + 19 * 4, &sph19, 4);
        const std::uint64_t words[] = {
            0,
            0x5080000000070000ull | (3ull << 20),  // MUFU.LG2 R0, R0
            0x5080000000070001ull | (2ull << 20),  // MUFU.EX2 R1, R0
            0x5080000000070002ull | (4ull << 20),  // MUFU.RCP R2, R0
            0,
            0x5080000000070003ull | (5ull << 20),  // MUFU.RSQ R3, R0
            0x5c68000000170000ull | (1ull << 50),  // FMUL.SAT R0, R0, R1
            0x5c60038000270101ull,                 // FMNMX R1, R1, R2, PT
            0,
            0xe30000000007000full,                 // EXIT
            0xe2400fffff87000full,                 // BRA self
            0, 0, 0, 0, 0,
        };
        std::memcpy(prog.data() + 0x80, words, sizeof words);
        TranslateOptions fopt;
        fopt.stage = Stage::Fragment;
        std::vector<std::uint32_t> spv;
        ShaderIO io;
        CHECK(translate(prog.data(), prog.size(), fopt, spv, io));
        CHECK(io.unsupported == 0);
        bool has_isnan = false, has_isinf = false, has_nclamp = false, has_nmin = false, has_nmax = false, has_hdr_clamp = false;
        const std::uint32_t k65000Bits = 0x477de800u;  // 65000.0f
        for (std::uint32_t w : spv)
            if (w == k65000Bits) has_hdr_clamp = true;
        for (std::size_t i = 5; i < spv.size();) {
            const std::uint32_t w = spv[i];
            const std::uint16_t wc = static_cast<std::uint16_t>(w >> 16);
            const std::uint16_t op = static_cast<std::uint16_t>(w & 0xffffu);
            if (op == 156) has_isnan = true;
            if (op == 157) has_isinf = true;
            if (op == 12 && wc >= 5) {  // OpExtInst
                if (spv[i + 4] == 79) has_nmin = true;
                if (spv[i + 4] == 80) has_nmax = true;
                if (spv[i + 4] == 81) has_nclamp = true;
            }
            if (wc == 0) break;
            i += wc;
        }
        CHECK(has_isnan && has_isinf && has_nclamp && (has_nmin || has_nmax) && has_hdr_clamp);
    }

    // SSY with bits [19:16] == 0 (matching real ARMS font/PBR shaders) pushes unconditionally without gating on P0.
    {
        std::vector<std::uint8_t> prog(0x80 + 8 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x61;
        std::memcpy(prog.data(), &magic, 4);
        std::memcpy(prog.data() + 0x30, &sph0, 4);
        const std::uint64_t words[8] = {
            0,
            0xe290000001800000ull,  // SSY +24 -> word 5 (bits [19:16] == 0, not @P0)
            0xf0f800000007000full,  // SYNC
            0x50b0000000070f00ull,  // NOP
            0,
            0xe30000000007000full,  // EXIT
            0xe2400fffff87000full,  // BRA self
            0,
        };
        std::memcpy(prog.data() + 0x80, words, sizeof words);
        TranslateOptions opt;
        std::vector<std::uint32_t> spv;
        ShaderIO io;
        CHECK(translate(prog.data(), prog.size(), opt, spv, io));
        CHECK(io.unsupported == 0);
        int sel_merges = 0, br_conds = 0;
        for (std::size_t i = 5; i < spv.size();) {
            const std::uint32_t w = spv[i];
            const std::uint16_t wc = static_cast<std::uint16_t>(w >> 16);
            const std::uint16_t op = static_cast<std::uint16_t>(w & 0xffffu);
            if (op == 247) ++sel_merges;  // OpSelectionMerge
            if (op == 250) ++br_conds;    // OpBranchConditional
            if (wc == 0) break;
            i += wc;
        }
        CHECK(sel_merges == 1 && br_conds == 1);
    }

    // Skinned vertex shader pattern: integer BLENDINDICES (ALD) -> XMAD_IMM bone byte offset -> LDC.64 c[5] -> AST.
    {
        std::vector<std::uint8_t> prog(0x80 + 8 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x61;
        std::memcpy(prog.data(), &magic, 4);
        std::memcpy(prog.data() + 0x30, &sph0, 4);
        const std::uint64_t words[8] = {
            0,
            0xefd800000007ff01ull | (0x80ull << 20),  // ALD R1, a[0x80]
            0x36007f8003070102ull,                    // XMAD_IMM R2, R1, 48, RZ
            0xef95005000070204ull,                    // LDC.64 R4, c[5][R2+0]
            0,
            0xeff000000707ff04ull,                    // AST a[0x70], R4
            0xe30000000007000full,                    // EXIT
            0xe2400fffff87000full,                    // BRA self
        };
        std::memcpy(prog.data() + 0x80, words, sizeof words);
        TranslateOptions opt;
        opt.int_inputs = 1u << 0;
        std::vector<std::uint32_t> spv;
        ShaderIO io;
        CHECK(translate(prog.data(), prog.size(), opt, spv, io));
        CHECK(io.unsupported == 0);
        CHECK((io.ubo_mask & (1u << 5)) != 0);
        CHECK((io.inputs & 1u) != 0);
    }

    // Multi-frame UBO slice allocator and NVNsync submit serial ring tracking.
    {
        UboSliceAllocator slices[3] = {{0, 1024, 0}, {1024, 1024, 0}, {2048, 1024, 0}};
        const std::uint64_t a0 = slices[0].alloc(128, 256);
        const std::uint64_t a1 = slices[0].alloc(300, 256);
        const std::uint64_t b0 = slices[1].alloc(256, 256);
        CHECK(a0 == 0 && a1 == 256 && b0 == 1024);
        CHECK(slices[0].alloc(600, 256) == UINT64_MAX);  // 256+300=556 -> align 256 = 768; 768+600 > 1024
        slices[0].reset();
        CHECK(slices[0].alloc(64, 256) == 0);

        FrameRingState<3> ring;
        const std::size_t s0 = ring.next_slot(), s1 = ring.next_slot(), s2 = ring.next_slot(), s3 = ring.next_slot();
        CHECK(s0 == 0 && s1 == 1 && s2 == 2 && s3 == 0);
        ring.mark_submitted(0, 1);
        ring.mark_submitted(1, 2);
        ring.mark_submitted(2, 3);
        CHECK(ring.find_slot_for_serial(0) == -1);
        CHECK(ring.find_slot_for_serial(1) == 0);
        CHECK(ring.find_slot_for_serial(2) == 1);
        CHECK(ring.find_slot_for_serial(3) == 2);
        ring.mark_completed(0);
        CHECK(ring.completed_serial == 1);
        CHECK(ring.find_slot_for_serial(1) == -1);
        CHECK(ring.find_slot_for_serial(2) == 1);
        ring.mark_completed(2);
        CHECK(ring.completed_serial == 3);
        CHECK(ring.find_slot_for_serial(2) == -1 && ring.find_slot_for_serial(3) == -1);
    }

    // Persistent VkPipelineCache header/checksum validation.
    {
        vk::PipelineCacheIdentity id{0x10DE, 0x2684, 0x88740000, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}};
        const std::vector<std::uint8_t> payload = {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04, 0x55, 0xAA};
        std::vector<std::uint8_t> blob = vk::pack_pipeline_cache_blob(id, payload.data(), payload.size());
        const std::uint8_t* out_ptr = nullptr;
        std::size_t out_sz = 0;
        CHECK(vk::unpack_pipeline_cache_blob(blob.data(), blob.size(), id, out_ptr, out_sz));
        CHECK(out_sz == payload.size() && std::memcmp(out_ptr, payload.data(), payload.size()) == 0);

        // Driver or GPU mismatch must reject.
        vk::PipelineCacheIdentity other = id;
        other.driver_version += 1;
        CHECK(!vk::unpack_pipeline_cache_blob(blob.data(), blob.size(), other, out_ptr, out_sz));
        other = id;
        other.pipeline_cache_uuid[7] ^= 0xFF;
        CHECK(!vk::unpack_pipeline_cache_blob(blob.data(), blob.size(), other, out_ptr, out_sz));

        // Payload bitflip or truncation must reject.
        std::vector<std::uint8_t> corrupt = blob;
        corrupt.back() ^= 0x01;
        CHECK(!vk::unpack_pipeline_cache_blob(corrupt.data(), corrupt.size(), id, out_ptr, out_sz));
        CHECK(!vk::unpack_pipeline_cache_blob(blob.data(), blob.size() - 1, id, out_ptr, out_sz));
    }

    // FpsTracker, 60 Hz FramePacer, and HudBitmap rasterizer.
    {
        constexpr std::int64_t kPeriod = 16'666'667LL;
        vk::FpsTracker fps;
        std::int64_t t = 1'000'000'000LL;
        for (int i = 0; i < 40; ++i) {
            fps.record(t);
            t += kPeriod;
        }
        CHECK(fps.sample_count() == 39);
        CHECK(std::fabs(fps.avg_fps() - 60.0) < 0.05);
        CHECK(std::fabs(fps.avg_frame_ms() - 16.6667) < 0.02);
        // Long pause (>2 s) resets window cleanly.
        fps.record(t + 5'000'000'000LL);
        CHECK(fps.sample_count() == 0);

        vk::FramePacer pacer;
        std::int64_t now = 100'000'000LL;
        CHECK(pacer.begin_wait(now, kPeriod) == 0);
        pacer.end_wait(now, kPeriod);
        CHECK(pacer.next_deadline_ns() == now + kPeriod);
        // Arriving 6 ms early asks to wait until exact deadline; 100 steady frames stay drift-free.
        for (int i = 0; i < 100; ++i) {
            const std::int64_t dl = pacer.begin_wait(now + 10'000'000LL, kPeriod);
            CHECK(dl == now + kPeriod);
            now = dl;
            pacer.end_wait(now, kPeriod);
        }
        CHECK(now == 100'000'000LL + 100LL * kPeriod);
        // Heavy stall (beyond the resync threshold) re-anchors to avoid a fast-forward burst.
        const std::int64_t stalled = now + 5 * kPeriod;
        CHECK(pacer.begin_wait(stalled, kPeriod) == 0);
        pacer.end_wait(stalled, kPeriod);
        CHECK(pacer.next_deadline_ns() == stalled + kPeriod);

        // No interval may drop below period - max_catchup, whatever the lateness pattern, at 60/120/144/240 Hz.
        for (const std::int64_t period : {kPeriod, 8'333'333LL, 6'944'444LL, 4'166'667LL}) {
            vk::FramePacer p;
            std::int64_t t_now = 1'000'000'000LL, prev = 0, min_dt = INT64_MAX;
            std::uint32_t rng = 12345u;
            for (int i = 0; i < 2000; ++i) {
                const std::int64_t dl = p.begin_wait(t_now, period);
                if (dl > t_now) t_now = dl;
                rng = rng * 1664525u + 1013904223u;
                const std::uint32_t r = rng >> 24;
                // Random jitter after the wait (0..~3 ms), sometimes a long hitch.
                t_now += (r % 7 == 0) ? 3 * period : static_cast<std::int64_t>(r) * 12'000LL;
                if (prev) min_dt = std::min(min_dt, t_now - prev);
                prev = t_now;
                p.end_wait(t_now, period);
            }
            CHECK(min_dt >= period - vk::FramePacer::max_catchup(period));
        }
        // Small lateness: next frame is at most max_catchup early.
        {
            vk::FramePacer p;
            p.end_wait(0, kPeriod);
            p.end_wait(kPeriod + 1'000'000LL, kPeriod);  // 1 ms late (< resync threshold)
            CHECK(p.next_deadline_ns() == kPeriod + 1'000'000LL + kPeriod - vk::FramePacer::max_catchup(kPeriod));
            // Live period change (e.g. 60 -> 120 FPS in F1 menu) immediately resyncs without waiting on the stale period.
            CHECK(p.begin_wait(kPeriod + 2'000'000LL, 8'333'333LL) == 0);
            p.end_wait(kPeriod + 2'000'000LL, 8'333'333LL);
            CHECK(p.next_deadline_ns() == kPeriod + 2'000'000LL + 8'333'333LL);
            // Reanchor after a post-wait present stall resets the next deadline cleanly.
            p.reanchor(kPeriod + 30'000'000LL, 8'333'333LL);
            CHECK(p.next_deadline_ns() == kPeriod + 30'000'000LL + 8'333'333LL);
        }
        // SimStepGate keeps gameplay at exact 60 Hz across 90/120/144/240/500 FPS and never fast-forwards after hitches.
        for (const int fps_rate : {90, 120, 144, 240, 500}) {
            vk::SimStepGate gate;
            const std::int64_t step_ns = (1'000'000'000LL + fps_rate / 2) / fps_rate;
            std::int64_t t_sim = 10'000'000'000LL;
            int ticks = 0;
            const int total_frames = fps_rate * 10;  // 10 simulated seconds
            for (int i = 0; i < total_frames; ++i) {
                if (gate.should_step(t_sim)) ++ticks;
                t_sim += step_ns;
            }
            CHECK(ticks >= 599 && ticks <= 601);
            // A 200 ms hitch advances exactly 1 step and never produces consecutive catch-up ticks on the next 120/240 Hz frame.
            t_sim += 200'000'000LL;
            CHECK(gate.should_step(t_sim));
            CHECK(!gate.should_step(t_sim + 4'166'667LL));
        }

        std::vector<std::uint8_t> hud(vk::HudBitmap::kByteSize, 0);
        vk::HudBitmap::render(hud.data(), "60.0 FPS | 16.67 ms", 60.0, true);
        // Check border pixel (0,0) and at least some bright green glyph pixels (G == 255 in BGRA byte 1).
        CHECK(hud[3] == 255 && hud[0] == 122 && hud[1] == 94 && hud[2] == 72);
        int glyph_px = 0;
        for (std::size_t i = 0; i < hud.size(); i += 4)
            if (hud[i + 1] == 255 && hud[i + 2] == 120) ++glyph_px;
        CHECK(glyph_px > 200);
    }

    // Resolution scaling, scissor/region mapping, anisotropy override, FragCoord scaling, and present SPIR-V blobs.
    {
        CHECK(is_scalable_render_target(1, 1920, 1080, false, false, false, 0, false));
        CHECK(is_scalable_render_target(1, 1872, 1053, false, false, false, 0, false));
        CHECK(is_scalable_render_target(1, 960, 540, false, false, false, 0, false));
        CHECK(!is_scalable_render_target(1, 1024, 1024, false, false, false, 0, false));  // square pow2 shadow/atlas
        CHECK(!is_scalable_render_target(1, 256, 144, false, false, false, 0, false));    // small UI
        CHECK(!is_scalable_render_target(1, 1920, 1080, true, false, false, 0, false));   // compressed
        CHECK(!is_scalable_render_target(1, 1920, 1080, false, true, false, 0, false));   // packaged
        CHECK(!is_scalable_render_target(1, 1920, 1080, false, false, true, 0, false));   // packaged layout
        CHECK(!is_scalable_render_target(1, 1920, 1080, false, false, false, 7680, false));  // linear strided
        CHECK(!is_scalable_render_target(1, 1920, 1080, false, false, false, 0, true));   // CPU uploaded
        CHECK(!is_scalable_render_target(4, 1920, 1080, false, false, false, 0, false));  // non-2D
        CHECK(!is_scalable_render_target(1, 2048, 1024, false, false, false, 0, false));  // pow2 x pow2 shadow cascade atlas
        CHECK(!is_scalable_render_target(1, 1024, 512, false, false, false, 0, false));   // pow2 x pow2 env/IBL map
        CHECK(!is_scalable_render_target(1, 768, 768, false, false, false, 0, false));    // square non-pow2 shadow map
        CHECK(!is_scalable_render_target(1, 1200, 400, false, false, false, 0, false));   // non-16:9 LUT/strip
        CHECK(!is_scalable_render_target(1, 1920, 1080, false, false, false, 0, false, true));  // integer format
        CHECK(is_scalable_render_target(1, 1920, 1088, false, false, false, 0, false));   // 16-aligned 1080p
        CHECK(is_scalable_render_target(1, 480, 270, false, false, false, 0, false));     // quarter-res bloom

        // Mip/layer counts used for guest layouts and VkImage creation.
        CHECK(texture_mip_count(10, 512, 512, 1) == 10 && texture_mip_count(20, 512, 512, 1) == 10);
        CHECK(texture_mip_count(1, 512, 512, 1) == 1 && texture_mip_count(0, 64, 1, 1) == 1);
        CHECK(texture_mip_count(9, 256, 128, 1) == 9 && texture_mip_count(16, 1, 1, 1) == 1);
        CHECK(texture_layer_count(8, 1) == 6 && texture_layer_count(9, 12) == 12 && texture_layer_count(4, 5) == 5);
        CHECK(texture_layer_count(1, 1) == 1 && texture_layer_count(2, 16) == 1);

        CHECK(scale_dimension(1920, 2) == 1920 && scale_dimension(1920, 3) == 2880 && scale_dimension(1920, 4) == 3840);
        CHECK(scale_dimension(1872, 3) == 2808 && scale_dimension(1053, 3) == 1580);
        CHECK(scale_dimension(3840, 4, 4096) == 4096);
        CHECK(scale_dimension_q(1920, 4) == 1920 && scale_dimension_q(1920, 5) == 2400 &&
              scale_dimension_q(1080, 5) == 1350 && scale_dimension_q(1920, 6) == 2880 &&
              scale_dimension_q(1920, 8) == 3840);
        CHECK(scale_dimension_q(1872, 5) == 2340 && scale_dimension_q(1053, 5) == 1316);

        const ScissorRect s1 = scale_scissor_rect(10, 20, 100, 50, 1920, 1080, 1920, 1080, true);
        CHECK(s1.x == 10 && s1.y == 1010 && s1.w == 100 && s1.h == 50);
        const ScissorRect s2 = scale_scissor_rect(10, 20, 100, 50, 1920, 1080, 3840, 2160, true);
        CHECK(s2.x == 20 && s2.y == 2020 && s2.w == 200 && s2.h == 100);
        const ScissorRect s3 = scale_scissor_rect(100, 200, 400, 300, 1920, 1080, 2880, 1620, false);
        CHECK(s3.x == 150 && s3.y == 300 && s3.w == 600 && s3.h == 450);

        const ScaledRect2D rg = scale_region_2d(0, 27, 1872, 1053, 1920, 1080, 2880, 1620);
        CHECK(rg.x0 == 0 && rg.y0 == 41 && rg.x1 == 2808 && rg.y1 == 1620);
        const ScaledRect2D tiny = scale_region_2d(1, 1, 1, 1, 1920, 1080, 3840, 2160);
        CHECK(tiny.x1 > tiny.x0 && tiny.y1 > tiny.y0);

        CHECK(should_override_anisotropy(5, 1, 0.f, 1000.f, 0));
        CHECK(should_override_anisotropy(3, 1, 0.f, 8.f, 0));
        CHECK(!should_override_anisotropy(0, 1, 0.f, 1000.f, 0));
        CHECK(!should_override_anisotropy(5, 0, 0.f, 1000.f, 0));
        CHECK(!should_override_anisotropy(1, 1, 0.f, 0.25f, 0));
        CHECK(!should_override_anisotropy(5, 1, 0.f, 0.f, 0));
        CHECK(!should_override_anisotropy(5, 1, 0.f, 1000.f, 1));

        // Fragment shader reading FragCoord (a[0x70]) emits scaling by frag_coord_inv_scale (0.5f).
        std::vector<std::uint8_t> fprog(0x80 + 8 * 8, 0);
        const std::uint32_t magic = 0x12345678, sph0 = 0x62, sph18 = 0xfu;
        std::memcpy(fprog.data(), &magic, 4);
        std::memcpy(fprog.data() + 0x30, &sph0, 4);
        std::memcpy(fprog.data() + 0x30 + 18 * 4, &sph18, 4);
        const std::uint64_t fwords[8] = {
            0,
            0xefd800000007ff00ull | (0x70ull << 20),  // ALD R0, a[0x70] (FragCoord.x)
            0xe30000000007000full,                    // EXIT
            0xe2400fffff87000full,                    // BRA self
            0, 0, 0, 0,
        };
        std::memcpy(fprog.data() + 0x80, fwords, sizeof fwords);
        const ShaderIO scanned = scan(fprog.data(), fprog.size(), Stage::Fragment);
        CHECK(scanned.reads_frag_coord);
        TranslateOptions fopt;
        fopt.stage = Stage::Fragment;
        fopt.frag_coord_inv_scale = 0.5f;
        std::vector<std::uint32_t> spv;
        ShaderIO fio;
        CHECK(translate(fprog.data(), fprog.size(), fopt, spv, fio));
        CHECK(fio.reads_frag_coord && fio.unsupported == 0);
        bool has_half_const = false, has_fmul = false;
        for (std::uint32_t w : spv)
            if (w == 0x3f000000u) has_half_const = true;
        for (std::size_t i = 5; i < spv.size();) {
            const std::uint16_t wc = static_cast<std::uint16_t>(spv[i] >> 16);
            const std::uint16_t op = static_cast<std::uint16_t>(spv[i] & 0xffffu);
            if (op == 133) has_fmul = true;  // OpFMul
            if (wc == 0) break;
            i += wc;
        }
        CHECK(has_half_const && has_fmul);

        CHECK(vk::kPresentVertSpvCount > 16 && vk::kPresentVertSpv[0] == 0x07230203u);
        CHECK(vk::kPresentFxaaFragSpvCount > 16 && vk::kPresentFxaaFragSpv[0] == 0x07230203u);
        CHECK(vk::kPresentFsrEasuFragSpvCount > 16 && vk::kPresentFsrEasuFragSpv[0] == 0x07230203u);
        CHECK(vk::kPresentFsrRcasFragSpvCount > 16 && vk::kPresentFsrRcasFragSpv[0] == 0x07230203u);
    }
    return test_result("gfx_test");
}

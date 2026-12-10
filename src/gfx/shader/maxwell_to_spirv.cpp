#include "gfx/shader/maxwell_to_spirv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <string_view>

#include "gfx/shader/maxwell_decode.h"
#include "gfx/shader/spirv_builder.h"

namespace armsvr::shader {
namespace {

using namespace spv;
constexpr std::uint32_t RZ = 255, PT = 7;
constexpr std::uint32_t kMaxWords = 0x4000;

inline std::uint32_t bits(std::uint64_t w, int lo, int n) { return static_cast<std::uint32_t>((w >> lo) & ((1ull << n) - 1)); }
inline std::int32_t sext(std::uint32_t v, int n) { return static_cast<std::int32_t>(v << (32 - n)) >> (32 - n); }
inline bool ends_with(std::string_view s, std::string_view suf) { return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf; }
inline bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }

struct Instr {
    std::uint32_t idx;  // word index in the stream (scheduling words included)
    std::uint64_t w;
    std::string_view name;
};

// Branch target (word index) of BRA/SSY/PBK: relative to the next instruction, in bytes.
std::uint32_t branch_target(const Instr& in) {
    const std::int64_t byte = static_cast<std::int64_t>(in.idx + 1) * 8 + sext(bits(in.w, 20, 24), 24);
    if (byte < 0) return 0;
    auto idx = static_cast<std::uint32_t>(byte / 8);
    if (is_sched_slot(idx)) ++idx;
    return idx;
}

// Decodes the stream until the end-of-program pattern (EXIT followed by the self-branch pad) or a run of zero words.
std::vector<Instr> decode(const std::uint8_t* code, std::size_t size) {
    std::vector<Instr> out;
    if (size <= kNvnHeaderSize + kSphSize) return out;
    const std::uint8_t* s = code + kNvnHeaderSize + kSphSize;
    const std::size_t words = std::min<std::size_t>((size - kNvnHeaderSize - kSphSize) / 8, kMaxWords);
    bool exited = false;
    int zeros = 0;
    for (std::uint32_t i = 0; i < words; ++i) {
        if (is_sched_slot(i)) continue;
        std::uint64_t w;
        std::memcpy(&w, s + i * 8, 8);
        if (exited && w == 0) break;  // zero padding after unconditional EXIT
        zeros = w ? 0 : zeros + 1;
        if (zeros >= 3) break;
        const OpInfo op = classify(w);
        if (exited && op.name == "BRA" && branch_target({i, w, op.name}) == i) break;  // trailing "BRA self" pad
        if (op.name == "EXIT" && bits(w, 16, 3) == PT && !bits(w, 19, 1)) exited = true;
        out.push_back({i, w, op.name});
    }
    return out;
}

std::uint32_t next_instr(std::uint32_t idx) {
    ++idx;
    if (is_sched_slot(idx)) ++idx;
    return idx;
}

// ---------------------------------------------------------------------------------------------------------------------
struct Translator {
    Module m;
    TranslateOptions opt;
    ShaderIO& io;
    std::vector<std::string> notes_seen;

    Id tVoid, tB, tU, tS, tF, tV4f, tV4u, tV4s, tV3f, tV2f, tPfU, tPfB;
    Id fn = 0;
    std::map<std::uint32_t, Id> regs, preds;
    Id pc = 0, done = 0, steps = 0, cc_zf = 0, cc_sf = 0, cc_cf = 0, cc_of = 0;
    Id ssy_stack = 0, ssy_sp = 0, pbk_stack = 0, pbk_sp = 0, lmem = 0, tStack = 0, tPfStackElem = 0, tPfLmem = 0;
    Id ubo_type = 0, ubo[kNumBanks] = {};
    Id in_vars[32] = {}, out_vars[32] = {}, position = 0, point_size = 0, frag_coord = 0, vertex_id = 0, instance_id = 0,
       frag_depth = 0;
    Id color_out[8] = {};
    Id tex_vars[kMaxTexSlots] = {};
    TexDim slot_dim[kMaxTexSlots] = {};
    std::vector<Id> interface;
    Id exit_block = 0;
    std::uint32_t exit_case = 0xFFFFFFFF;

    Translator(const TranslateOptions& o, ShaderIO& i) : opt(o), io(i) {}

    void note(const std::string& s) {
        ++io.unsupported;
        if (std::find(notes_seen.begin(), notes_seen.end(), s) == notes_seen.end()) {
            notes_seen.push_back(s);
            if (io.notes.size() < 16) io.notes.push_back(s);
        }
    }

    // ---- values -------------------------------------------------------------------------------------------------
    Id cu(std::uint32_t v) { return m.c_u32(v); }
    Id cf(float v) { return m.c_f32(v); }
    Id F(Id u) { return m.op(OpBitcast, tF, {u}); }
    Id U(Id f) { return m.op(OpBitcast, tU, {f}); }
    Id S(Id u) { return m.op(OpBitcast, tS, {u}); }
    Id regvar(std::uint32_t r) {
        auto& v = regs[r];
        if (!v) v = m.local(tPfU);
        return v;
    }
    Id get(std::uint32_t r) { return r >= RZ ? cu(0) : m.op(OpLoad, tU, {regvar(r)}); }
    void set(std::uint32_t r, Id v) {
        if (r < RZ) m.op0(OpStore, {regvar(r), v});
    }
    Id predvar(std::uint32_t p) {
        auto& v = preds[p];
        if (!v) v = m.local(tPfB);
        return v;
    }
    Id pred(std::uint32_t p, bool neg) {
        Id v = p == PT ? m.c_bool(true) : m.op(OpLoad, tB, {predvar(p)});
        return neg ? m.op(OpLogicalNot, tB, {v}) : v;
    }
    void setp(std::uint32_t p, Id v) {
        if (p != PT) m.op0(OpStore, {predvar(p), v});
    }

    Id ubo_var(std::uint32_t bank) {
        if (bank >= kNumBanks) bank = 0;
        if (!ubo[bank]) {
            const Id ptr = m.t_ptr(2, ubo_type);
            ubo[bank] = m.global(ptr, 2);
            m.decorate(ubo[bank], 34, {0});  // DescriptorSet 0
            m.decorate(ubo[bank], 33, {kUboBindingBase[opt.stage == Stage::Fragment] + bank});
            io.ubo_mask |= 1u << bank;
        }
        return ubo[bank];
    }
    Id cbuf_dyn(std::uint32_t bank, Id byte_off) {
        // Mask into the declared 4096-vec4 UBO window so negative/garbage LDC offsets never read out of bounds.
        const Id vec = m.op(OpBitwiseAnd, tU, {m.op(OpShiftRightLogical, tU, {byte_off, cu(4)}), cu(4095)});
        const Id comp = m.op(OpBitwiseAnd, tU, {m.op(OpShiftRightLogical, tU, {byte_off, cu(2)}), cu(3)});
        const Id p = m.op(OpAccessChain, m.t_ptr(2, tU), {ubo_var(bank), cu(0), vec, comp});
        return m.op(OpLoad, tU, {p});
    }
    Id cbuf(std::uint32_t bank, std::uint32_t byte_off) { return cbuf_dyn(bank, cu(byte_off)); }

    // ---- operand B by form ---------------------------------------------------------------------------------------
    static bool is_c(std::string_view n) { return ends_with(n, "_C") || ends_with(n, "_CR"); }
    Id cbuf_operand(std::uint64_t w) { return cbuf(bits(w, 34, 5), bits(w, 20, 14) * 4); }
    Id imm20_float(std::uint64_t w) { return cu((bits(w, 20, 19) | (bits(w, 56, 1) << 19)) << 12); }
    Id imm20_int(std::uint64_t w) { return cu(static_cast<std::uint32_t>(sext(bits(w, 20, 19) | (bits(w, 56, 1) << 19), 20))); }
    Id imm32(std::uint64_t w) { return cu(bits(w, 20, 32)); }
    Id opB(const Instr& in, bool float_imm) {
        const std::string_view n = in.name;
        if (ends_with(n, "_R") || ends_with(n, "_RR")) return get(bits(in.w, 20, 8));
        if (ends_with(n, "_RC")) return get(bits(in.w, 39, 8));
        if (is_c(n)) return cbuf_operand(in.w);
        if (ends_with(n, "_IMM")) return float_imm ? imm20_float(in.w) : imm20_int(in.w);
        if (ends_with(n, "32I")) return imm32(in.w);
        note(std::string("operand form of ") + std::string(n));
        return cu(0);
    }
    Id opC(const Instr& in) {  // third operand of FFMA-like ops
        const std::string_view n = in.name;
        if (ends_with(n, "_RC")) return cbuf_operand(in.w);
        return get(bits(in.w, 39, 8));
    }

    Id fabs(Id f) { return m.ext(tF, FAbs, {f}); }
    Id fneg(Id f) { return m.op(OpFNegate, tF, {f}); }
    Id fmod(Id f, bool abs, bool neg) {
        if (abs) f = fabs(f);
        if (neg) f = fneg(f);
        return f;
    }
    Id flush_nan(Id f) { return m.op(OpSelect, tF, {m.op(OpIsNan, tB, {f}), cf(0.f), f}); }
    Id is_nan_or_inf(Id f) { return m.op(OpLogicalOr, tB, {m.op(OpIsNan, tB, {f}), m.op(OpIsInf, tB, {f})}); }
    Id fsat(Id f, bool sat) { return sat ? flush_nan(m.ext(tF, NClamp, {f, cf(0.f), cf(1.f)})) : f; }

    Id fcmp(std::uint32_t op, Id a, Id b) {
        switch (op & 0xf) {
            case 0: return m.c_bool(false);
            case 1: return m.op(OpFOrdLessThan, tB, {a, b});
            case 2: return m.op(OpFOrdEqual, tB, {a, b});
            case 3: return m.op(OpFOrdLessThanEqual, tB, {a, b});
            case 4: return m.op(OpFOrdGreaterThan, tB, {a, b});
            case 5: return m.op(OpFOrdNotEqual, tB, {a, b});
            case 6: return m.op(OpFOrdGreaterThanEqual, tB, {a, b});
            case 7: return m.op(OpLogicalAnd, tB, {m.op(OpLogicalNot, tB, {m.op(OpIsNan, tB, {a})}),
                                                  m.op(OpLogicalNot, tB, {m.op(OpIsNan, tB, {b})})});
            case 8: return m.op(OpLogicalOr, tB, {m.op(OpIsNan, tB, {a}), m.op(OpIsNan, tB, {b})});
            case 9: return m.op(OpFUnordLessThan, tB, {a, b});
            case 10: return m.op(OpFUnordEqual, tB, {a, b});
            case 11: return m.op(OpFUnordLessThanEqual, tB, {a, b});
            case 12: return m.op(OpFUnordGreaterThan, tB, {a, b});
            case 13: return m.op(OpFUnordNotEqual, tB, {a, b});
            case 14: return m.op(OpFUnordGreaterThanEqual, tB, {a, b});
            default: return m.c_bool(true);
        }
    }
    Id icmp(std::uint32_t op, bool sign, Id a, Id b) {
        switch (op & 7) {
            case 0: return m.c_bool(false);
            case 1: return m.op(sign ? OpSLessThan : OpULessThan, tB, {a, b});
            case 2: return m.op(OpIEqual, tB, {a, b});
            case 3: return m.op(sign ? OpSLessThanEqual : OpULessThanEqual, tB, {a, b});
            case 4: return m.op(sign ? OpSGreaterThan : OpUGreaterThan, tB, {a, b});
            case 5: return m.op(OpINotEqual, tB, {a, b});
            case 6: return m.op(sign ? OpSGreaterThanEqual : OpUGreaterThanEqual, tB, {a, b});
            default: return m.c_bool(true);
        }
    }
    Id bop(std::uint32_t op, Id a, Id b) {
        switch (op & 3) {
            case 0: return m.op(OpLogicalAnd, tB, {a, b});
            case 1: return m.op(OpLogicalOr, tB, {a, b});
            case 2: return m.op(OpLogicalNotEqual, tB, {a, b});
            default: note("predicate bool op 3"); return a;
        }
    }
    // Writes the predicate pair of xSETP: pdst = cmp bop P, pdst2 = !cmp bop P.
    void setp_pair(std::uint64_t w, Id cmp) {
        const Id p = pred(bits(w, 39, 3), bits(w, 42, 1));
        const std::uint32_t op = bits(w, 45, 2);
        setp(bits(w, 3, 3), bop(op, cmp, p));
        setp(bits(w, 0, 3), bop(op, m.op(OpLogicalNot, tB, {cmp}), p));
    }
    Id set_result(std::uint64_t w, Id r, bool bf) {
        const Id p = pred(bits(w, 39, 3), bits(w, 42, 1));
        r = bop(bits(w, 45, 2), r, p);
        return bf ? U(m.op(OpSelect, tF, {r, cf(1.f), cf(0.f)})) : m.op(OpSelect, tU, {r, cu(0xFFFFFFFFu), cu(0)});
    }
    void write_cc_int(Id res, Id carry = 0, Id ovf = 0) {
        m.op0(OpStore, {cc_zf, m.op(OpIEqual, tB, {res, cu(0)})});
        m.op0(OpStore, {cc_sf, m.op(OpSLessThan, tB, {S(res), cu(0)})});
        m.op0(OpStore, {cc_cf, carry ? carry : m.c_bool(false)});
        m.op0(OpStore, {cc_of, ovf ? ovf : m.c_bool(false)});
    }
    Id test_cc(std::uint32_t cc) {
        const Id zf = m.op(OpLoad, tB, {cc_zf});
        const Id sf = m.op(OpLoad, tB, {cc_sf});
        const Id cf_v = m.op(OpLoad, tB, {cc_cf});
        const Id of_v = m.op(OpLoad, tB, {cc_of});
        switch (cc & 0x1f) {
            case 0x00: return m.c_bool(false);
            case 0x01: case 0x09: return m.op(OpLogicalNotEqual, tB, {sf, of_v});  // LT
            case 0x02: case 0x0a: return zf;  // EQ
            case 0x03: case 0x0b: return m.op(OpLogicalOr, tB, {zf, m.op(OpLogicalNotEqual, tB, {sf, of_v})});  // LE
            case 0x04: case 0x0c: return m.op(OpLogicalAnd, tB, {m.op(OpLogicalNot, tB, {zf}), m.op(OpLogicalEqual, tB, {sf, of_v})});  // GT
            case 0x05: case 0x0d: return m.op(OpLogicalNot, tB, {zf});  // NE
            case 0x06: case 0x0e: return m.op(OpLogicalEqual, tB, {sf, of_v});  // GE
            case 0x11: return cf_v;  // CF / ULT
            case 0x16: return m.op(OpLogicalNot, tB, {cf_v});  // UGE
            default: return m.c_bool(true);
        }
    }

    // ---- attributes ---------------------------------------------------------------------------------------------
    Id in_var(std::uint32_t loc) {
        if (loc >= 32) loc = 31;
        if (!in_vars[loc]) {
            const bool is_uint = opt.stage == Stage::Vertex && (((opt.int_inputs | opt.uscaled_inputs) >> loc) & 1);
            const bool is_sint = opt.stage == Stage::Vertex && !is_uint && (((opt.sint_inputs | opt.sscaled_inputs) >> loc) & 1);
            const Id t = is_uint ? tV4u : (is_sint ? tV4s : tV4f);
            in_vars[loc] = m.global(m.t_ptr(1, t), 1);
            io.inputs |= 1u << loc;
            m.decorate(in_vars[loc], 30, {loc});
            if (opt.stage == Stage::Fragment && (io.flat_inputs >> loc & 1)) m.decorate(in_vars[loc], 14);
            interface.push_back(in_vars[loc]);
        }
        return in_vars[loc];
    }
    Id out_var(std::uint32_t loc) {
        if (loc >= 32) loc = 31;
        if (!out_vars[loc]) {
            out_vars[loc] = m.global(m.t_ptr(3, tV4f), 3);
            m.decorate(out_vars[loc], 30, {loc});
            interface.push_back(out_vars[loc]);
        }
        return out_vars[loc];
    }
    Id builtin(Id& var, std::uint32_t storage, Id type, std::uint32_t which) {
        if (!var) {
            var = m.global(m.t_ptr(storage, type), storage);
            m.decorate(var, 11, {which});
            interface.push_back(var);
        }
        return var;
    }
    Id load_attr(std::uint32_t addr) {  // 32-bit attribute word as uint bits
        if (opt.stage == Stage::Vertex) {
            if (addr == 0x2f8 || addr == 0x2fc) {
                Id& v = addr == 0x2fc ? vertex_id : instance_id;
                builtin(v, 1, tS, addr == 0x2fc ? 42 : 43);
                return m.op(OpBitcast, tU, {m.op(OpLoad, tS, {v})});
            }
            if (addr >= 0x80 && addr < 0x280) {
                const std::uint32_t loc = (addr - 0x80) / 16, c = (addr / 4) & 3;
                const bool is_uint = ((opt.int_inputs | opt.uscaled_inputs) >> loc) & 1;
                const bool is_sint = !is_uint && (((opt.sint_inputs | opt.sscaled_inputs) >> loc) & 1);
                const Id elem_t = is_uint ? tU : (is_sint ? tS : tF);
                const Id p = m.op(OpAccessChain, m.t_ptr(1, elem_t), {in_var(loc), cu(c)});
                const Id v = m.op(OpLoad, elem_t, {p});
                if (is_uint) return (opt.uscaled_inputs >> loc & 1) ? U(m.op(OpConvertUToF, tF, {v})) : v;
                if (is_sint) return (opt.sscaled_inputs >> loc & 1) ? U(m.op(OpConvertSToF, tF, {v})) : m.op(OpBitcast, tU, {v});
                return U(v);
            }
        } else {
            if (addr >= 0x70 && addr < 0x80) {
                builtin(frag_coord, 1, tV4f, 15);
                const std::uint32_t comp = (addr - 0x70) / 4;
                if (comp < 2) io.reads_frag_coord = true;
                const Id p = m.op(OpAccessChain, m.t_ptr(1, tF), {frag_coord, cu(comp)});
                Id val = m.op(OpLoad, tF, {p});
                if (comp < 2 && opt.frag_coord_inv_scale != 1.0f) {
                    val = m.op(OpFMul, tF, {val, cf(opt.frag_coord_inv_scale)});
                }
                return U(val);
            }
            if (addr >= 0x80 && addr < 0x280) {
                const std::uint32_t loc = (addr - 0x80) / 16, c = (addr / 4) & 3;
                const Id p = m.op(OpAccessChain, m.t_ptr(1, tF), {in_var(loc), cu(c)});
                return U(m.op(OpLoad, tF, {p}));
            }
        }
        note("attribute address " + std::to_string(addr));
        return cu(0);
    }
    void store_attr(std::uint32_t addr, Id u) {  // VS outputs
        if (addr == 0x6c) {
            builtin(point_size, 3, tF, 1);  // BuiltIn PointSize
            m.op0(OpStore, {point_size, F(u)});
            return;
        }
        if (addr >= 0x70 && addr < 0x80) {
            builtin(position, 3, tV4f, 0);
            const Id p = m.op(OpAccessChain, m.t_ptr(3, tF), {position, cu((addr - 0x70) / 4)});
            m.op0(OpStore, {p, F(u)});
            return;
        }
        if (addr >= 0x80 && addr < 0x280) {
            const std::uint32_t loc = (addr - 0x80) / 16;
            io.outputs |= 1u << loc;
            const Id p = m.op(OpAccessChain, m.t_ptr(3, tF), {out_var(loc), cu((addr / 4) & 3)});
            m.op0(OpStore, {p, F(u)});
            return;
        }
        note("store to attribute " + std::to_string(addr));
    }

    // ---- textures -----------------------------------------------------------------------------------------------
    static std::uint32_t tid_to_slot(std::uint32_t tid) { return tid >= 8 ? (tid - 8) / 2 : tid; }  // see DESIGN.md

    static TexDim tex_dim_from_maxwell(std::uint32_t dim) {
        switch (dim) {
            case 0: return TexDim::Tex1D;
            case 1: return TexDim::Tex1DArray;
            case 2: return TexDim::Tex2D;
            case 3: return TexDim::Tex2DArray;
            case 4: return TexDim::Tex3D;
            case 6: return TexDim::Cube;
            case 7: return TexDim::CubeArray;
            default: return TexDim::Tex2D;
        }
    }
    static TexDim tex_dim_from_texs(std::uint32_t info) {
        switch (info) {
            case 0: return TexDim::Tex1D;
            case 7:
            case 8:
            case 9: return TexDim::Tex2DArray;
            case 10:
            case 11: return TexDim::Tex3D;
            case 12:
            case 13: return TexDim::Cube;
            default: return TexDim::Tex2D;
        }
    }
    static std::uint32_t coord_arity(TexDim d) {
        switch (d) {
            case TexDim::Tex1D: return 1;
            case TexDim::Tex1DArray:
            case TexDim::Tex2D: return 2;
            case TexDim::CubeArray: return 4;
            default: return 3;
        }
    }
    Id image_type_of(TexDim d) {
        switch (d) {
            case TexDim::Tex1D:      m.capability(43); return m.t_image(0, false);  // Sampled1D
            case TexDim::Tex1DArray: m.capability(43); return m.t_image(0, true);
            case TexDim::Tex2DArray: return m.t_image(1, true);
            case TexDim::Tex3D:      return m.t_image(2, false);
            case TexDim::Cube:       return m.t_image(3, false);
            case TexDim::CubeArray:  m.capability(45); return m.t_image(3, true);  // SampledCubeArray
            default:                 return m.t_image(1, false);
        }
    }
    Id tex_var(std::uint32_t slot, TexDim dim) {
        if (slot >= kMaxTexSlots) slot = 0;
        if (dim == TexDim::None) dim = TexDim::Tex2D;
        if (slot_dim[slot] == TexDim::None) slot_dim[slot] = dim;
        const TexDim use = slot_dim[slot];
        if (!tex_vars[slot]) {
            const Id st = m.t_sampled(image_type_of(use));
            tex_vars[slot] = m.global(m.t_ptr(0, st), 0);
            m.decorate(tex_vars[slot], 34, {0});
            m.decorate(tex_vars[slot], 33, {kTexBindingBase[opt.stage == Stage::Fragment] + slot});
            io.tex_slots |= 1u << slot;
            io.tex_dim[slot] = use;
        }
        return tex_vars[slot];
    }
    Id adapt_coord(Id coord, TexDim from, TexDim to) {
        const std::uint32_t na = coord_arity(from), nb = coord_arity(to);
        if (na == nb) return coord;
        Id comp[4] = {cf(0.f), cf(0.f), cf(0.f), cf(0.f)};
        if (na == 1) comp[0] = coord;
        else
            for (std::uint32_t i = 0; i < na && i < 4; ++i) comp[i] = m.op(OpCompositeExtract, tF, {coord, i});
        if (nb == 1) return comp[0];
        if (nb == 2) return m.op(OpCompositeConstruct, tV2f, {comp[0], comp[1]});
        if (nb == 3) return m.op(OpCompositeConstruct, tV3f, {comp[0], comp[1], comp[2]});
        return m.op(OpCompositeConstruct, tV4f, {comp[0], comp[1], comp[2], comp[3]});
    }
    Id sample_tex(std::uint32_t slot, TexDim dim, Id coord, int lod_mode, Id lod_or_bias, bool dc, Id dref) {
        if (slot >= kMaxTexSlots) slot = 0;
        const Id tv = tex_var(slot, dim);
        const TexDim use = slot_dim[slot];
        coord = adapt_coord(coord, dim, use);
        const Id smp = m.op(OpLoad, m.t_sampled(image_type_of(use)), {tv});
        Id texel;
        if (lod_mode == 3) {
            texel = m.op(OpImageSampleExplicitLod, tV4f, {smp, coord, 2 /* Lod */, lod_or_bias});
        } else if (lod_mode == 1 || opt.stage != Stage::Fragment) {
            texel = m.op(OpImageSampleExplicitLod, tV4f, {smp, coord, 2 /* Lod */, cf(0.f)});
        } else if (lod_mode == 2) {
            texel = m.op(OpImageSampleImplicitLod, tV4f, {smp, coord, 1 /* Bias */, lod_or_bias});
        } else {
            texel = m.op(OpImageSampleImplicitLod, tV4f, {smp, coord});
        }
        if (dc) {
            const Id z0 = m.op(OpCompositeExtract, tF, {texel, 0});
            const Id cmp = m.op(OpFOrdLessThanEqual, tB, {dref, z0});
            const Id res = m.op(OpSelect, tF, {cmp, cf(1.f), cf(0.f)});
            texel = m.op(OpCompositeConstruct, tV4f, {res, res, res, res});
        }
        return texel;
    }
    void write_tex_mask(std::uint32_t rd, std::uint32_t mask, Id texel) {
        std::uint32_t out = 0;
        for (std::uint32_t c = 0; c < 4; ++c) {
            if (!(mask >> c & 1)) continue;
            set(rd + out, U(m.op(OpCompositeExtract, tF, {texel, c})));
            ++out;
        }
    }
    Id tex_coord_seq(TexDim d, std::uint32_t ra) {
        switch (d) {
            case TexDim::Tex1D:      return F(get(ra));
            case TexDim::Tex1DArray: return m.op(OpCompositeConstruct, tV2f, {F(get(ra + 1)), m.op(OpConvertUToF, tF, {get(ra)})});
            case TexDim::Tex2D:      return m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(ra + 1))});
            case TexDim::Tex2DArray:
                return m.op(OpCompositeConstruct, tV3f, {F(get(ra + 1)), F(get(ra + 2)), m.op(OpConvertUToF, tF, {get(ra)})});
            case TexDim::Tex3D:
            case TexDim::Cube:       return m.op(OpCompositeConstruct, tV3f, {F(get(ra)), F(get(ra + 1)), F(get(ra + 2))});
            case TexDim::CubeArray:
                return m.op(OpCompositeConstruct, tV4f,
                            {F(get(ra + 1)), F(get(ra + 2)), F(get(ra + 3)), m.op(OpConvertUToF, tF, {get(ra)})});
            default:                 return m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(ra + 1))});
        }
    }

    void tex(const Instr& in) {
        const std::uint64_t w = in.w;
        const std::uint32_t rd = bits(w, 0, 8), ra = bits(w, 8, 8), rb = bits(w, 20, 8);
        const TexDim dim = tex_dim_from_maxwell(bits(w, 28, 3));
        const std::uint32_t mask = bits(w, 31, 4), slot = tid_to_slot(bits(w, 36, 13));
        const bool dc = bits(w, 50, 1) != 0;
        const int lod_mode = static_cast<int>(bits(w, 55, 2));
        const Id coord = tex_coord_seq(dim, ra);
        const Id b = rb < RZ ? F(get(rb)) : cf(0.f);
        const Id texel = sample_tex(slot, dim, coord, lod_mode, b, dc, b);
        write_tex_mask(rd, mask, texel);
    }

    void texs(const Instr& in) {
        static constexpr std::uint32_t lut[4][8] = {
            {0, 0, 0, 0, 0, 0, 0, 0},
            {0x1, 0x2, 0x4, 0x8, 0x3, 0x9, 0xa, 0xc},
            {0x1, 0x2, 0x4, 0x8, 0x3, 0x9, 0xa, 0xc},
            {0x7, 0xb, 0xd, 0xe, 0xf, 0xf, 0xf, 0xf},
        };
        const std::uint64_t w = in.w;
        const std::uint32_t rd0 = bits(w, 0, 8), ra = bits(w, 8, 8), rb = bits(w, 20, 8), rd1 = bits(w, 28, 8);
        const std::uint32_t info = bits(w, 53, 4), swz = bits(w, 50, 3);
        const std::uint32_t mask = lut[(rd0 != RZ) + (rd1 != RZ) * 2][swz];
        const std::uint32_t slot = tid_to_slot(bits(w, 36, 13));
        TexDim dim = TexDim::Tex2D;
        int lod_mode = 0;
        bool dc = false;
        Id coord = 0, lod = cf(0.f), dref = cf(0.f);
        switch (info) {
            case 0:
                dim = TexDim::Tex1D;
                lod_mode = 1;
                coord = F(get(ra));
                break;
            case 1: coord = m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(rb))}); break;
            case 2:
                lod_mode = 1;
                coord = m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(rb))});
                break;
            case 3:
                lod_mode = 3;
                coord = m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(ra + 1))});
                lod = F(get(rb));
                break;
            case 4:
                dc = true;
                coord = m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(ra + 1))});
                dref = F(get(rb));
                break;
            case 5:
                lod_mode = 3;
                dc = true;
                coord = m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(ra + 1))});
                dref = F(get(rb));
                break;
            case 6:
                lod_mode = 1;
                dc = true;
                coord = m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(ra + 1))});
                dref = F(get(rb));
                break;
            case 7:
                dim = TexDim::Tex2DArray;
                lod_mode = 1;
                coord = m.op(OpCompositeConstruct, tV3f,
                             {F(get(ra + 1)), F(get(rb)), m.op(OpConvertUToF, tF, {get(ra)})});
                break;
            case 8:
                dim = TexDim::Tex2DArray;
                lod_mode = 1;
                dc = true;
                coord = m.op(OpCompositeConstruct, tV3f,
                             {F(get(ra + 1)), F(get(ra + 2)), m.op(OpConvertUToF, tF, {get(ra)})});
                dref = F(get(rb));
                break;
            case 9:
                dim = TexDim::Tex2DArray;
                coord = m.op(OpCompositeConstruct, tV3f,
                             {F(get(ra + 1)), F(get(rb)), m.op(OpConvertUToF, tF, {get(ra)})});
                break;
            case 10:
                dim = TexDim::Tex3D;
                coord = m.op(OpCompositeConstruct, tV3f, {F(get(ra)), F(get(ra + 1)), F(get(rb))});
                break;
            case 11:
                dim = TexDim::Tex3D;
                lod_mode = 1;
                coord = m.op(OpCompositeConstruct, tV3f, {F(get(ra)), F(get(ra + 1)), F(get(rb))});
                break;
            case 12:
                dim = TexDim::Cube;
                coord = m.op(OpCompositeConstruct, tV3f, {F(get(ra)), F(get(ra + 1)), F(get(rb))});
                break;
            case 13:
                dim = TexDim::Cube;
                lod_mode = 3;
                coord = m.op(OpCompositeConstruct, tV3f, {F(get(ra)), F(get(ra + 1)), F(get(rb))});
                lod = F(get(rb + 1));
                break;
            default:
                note("TEXS texture_info " + std::to_string(info));
                coord = m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(rb))});
        }
        const Id texel = sample_tex(slot, dim, coord, lod_mode, lod, dc, dref);
        std::uint32_t out = 0;
        for (std::uint32_t c = 0; c < 4; ++c) {
            if (!(mask >> c & 1)) continue;
            const Id v = U(m.op(OpCompositeExtract, tF, {texel, c}));
            const std::uint32_t dst = rd1 != RZ ? (out < 2 ? rd0 + out : rd1 + out - 2) : rd0 + out;
            set(dst, v);
            ++out;
        }
    }

    void tld4s(const Instr& in) {
        const std::uint64_t w = in.w;
        const std::uint32_t rd0 = bits(w, 0, 8), ra = bits(w, 8, 8), rb = bits(w, 20, 8), rd1 = bits(w, 28, 8);
        const std::uint32_t slot = tid_to_slot(bits(w, 36, 13));
        const std::uint32_t comp = bits(w, 52, 2);
        const Id tv = tex_var(slot, TexDim::Tex2D);
        const TexDim use = slot_dim[slot];
        Id coord = m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(rb))});
        coord = adapt_coord(coord, TexDim::Tex2D, use);
        const Id smp = m.op(OpLoad, m.t_sampled(image_type_of(use)), {tv});
        const Id texel = m.op(OpImageGather, tV4f, {smp, coord, cu(comp)});
        for (std::uint32_t c = 0; c < 4; ++c) {
            const Id v = U(m.op(OpCompositeExtract, tF, {texel, c}));
            const std::uint32_t dst = rd1 != RZ ? (c < 2 ? rd0 + c : rd1 + c - 2) : rd0 + c;
            set(dst, v);
        }
    }

    void tld4(const Instr& in) {
        const std::uint64_t w = in.w;
        const std::uint32_t rd = bits(w, 0, 8), ra = bits(w, 8, 8);
        const TexDim dim = tex_dim_from_maxwell(bits(w, 28, 3));
        const std::uint32_t mask = bits(w, 31, 4), slot = tid_to_slot(bits(w, 36, 13)), comp = bits(w, 54, 2);
        const Id tv = tex_var(slot, dim);
        const TexDim use = slot_dim[slot];
        const Id coord = adapt_coord(tex_coord_seq(dim, ra), dim, use);
        const Id smp = m.op(OpLoad, m.t_sampled(image_type_of(use)), {tv});
        const Id texel = m.op(OpImageGather, tV4f, {smp, coord, cu(comp)});
        write_tex_mask(rd, mask, texel);
    }

    void txq(const Instr& in) {
        const std::uint64_t w = in.w;
        const std::uint32_t rd = bits(w, 0, 8), ra = bits(w, 8, 8);
        const std::uint32_t query = bits(w, 22, 6), mask = bits(w, 31, 4), slot = tid_to_slot(bits(w, 36, 13));
        m.capability(50);  // ImageQuery
        const Id tv = tex_var(slot, TexDim::Tex2D);
        const TexDim use = slot_dim[slot];
        const Id img_t = image_type_of(use);
        const Id smp = m.op(OpLoad, m.t_sampled(img_t), {tv});
        const Id img = m.op(OpImage, img_t, {smp});
        Id vals[4] = {cu(0), cu(0), cu(0), cu(0)};
        if (query == 1) {  // TEX_HEADER_DIMENSION
            const Id lod = get(ra);
            if (use == TexDim::Tex1D) {
                vals[0] = m.op(OpImageQuerySizeLod, tU, {img, lod});
            } else if (use == TexDim::Tex1DArray || use == TexDim::Tex2D || use == TexDim::Cube) {
                const Id sz = m.op(OpImageQuerySizeLod, m.t_vec(tU, 2), {img, lod});
                vals[0] = m.op(OpCompositeExtract, tU, {sz, 0});
                vals[1] = m.op(OpCompositeExtract, tU, {sz, 1});
            } else {
                const Id sz = m.op(OpImageQuerySizeLod, m.t_vec(tU, 3), {img, lod});
                vals[0] = m.op(OpCompositeExtract, tU, {sz, 0});
                vals[1] = m.op(OpCompositeExtract, tU, {sz, 1});
                vals[2] = m.op(OpCompositeExtract, tU, {sz, 2});
            }
            vals[3] = m.op(OpImageQueryLevels, tU, {img});
        } else {
            note("TXQ query " + std::to_string(query));
        }
        std::uint32_t out = 0;
        for (std::uint32_t c = 0; c < 4; ++c)
            if (mask >> c & 1) set(rd + out++, vals[c]);
    }

    void tmml(const Instr& in) {
        const std::uint64_t w = in.w;
        const std::uint32_t rd = bits(w, 0, 8), ra = bits(w, 8, 8), rb = bits(w, 20, 8);
        const TexDim dim = tex_dim_from_maxwell(bits(w, 28, 3));
        const std::uint32_t mask = bits(w, 31, 4), slot = tid_to_slot(bits(w, 36, 13));
        const Id tv = tex_var(slot, dim);
        const TexDim use = slot_dim[slot];
        Id vals[4] = {cu(0), cu(0), cu(0), cu(0)};
        if (opt.stage == Stage::Fragment) {
            m.capability(50);  // ImageQuery
            Id coord = dim == TexDim::Tex1D ? F(get(ra)) : m.op(OpCompositeConstruct, tV2f, {F(get(ra)), F(get(rb))});
            if (dim == TexDim::Tex3D || dim == TexDim::Cube)
                coord = m.op(OpCompositeConstruct, tV3f, {F(get(ra)), F(get(ra + 1)), F(get(rb))});
            coord = adapt_coord(coord, dim, use);
            const Id smp = m.op(OpLoad, m.t_sampled(image_type_of(use)), {tv});
            const Id lod = m.op(OpImageQueryLod, tV2f, {smp, coord});
            vals[0] = U(m.op(OpCompositeExtract, tF, {lod, 0}));
            vals[1] = U(m.op(OpCompositeExtract, tF, {lod, 1}));
        }
        std::uint32_t out = 0;
        for (std::uint32_t c = 0; c < 4; ++c)
            if (mask >> c & 1) set(rd + out++, vals[c]);
    }

    // ---- one instruction (not control flow) ---------------------------------------------------------------------
    void emit(const Instr& in) {
        const std::uint64_t w = in.w;
        const std::string_view n = in.name;
        const std::uint32_t rd = bits(w, 0, 8), ra = bits(w, 8, 8);
        ++io.instructions;

        if (starts_with(n, "FFMA")) {
            const bool sat = bits(w, 50, 1);
            Id a = F(get(ra)), b = F(opB(in, true)), c = F(opC(in));
            if (bits(w, 48, 1)) b = fneg(b);
            if (bits(w, 49, 1)) c = fneg(c);
            set(rd, U(fsat(flush_nan(m.ext(tF, Fma, {a, b, c})), sat)));
        } else if (n == "FMUL32I") {
            set(rd, U(fsat(flush_nan(m.op(OpFMul, tF, {F(get(ra)), F(imm32(w))})), bits(w, 55, 1))));
        } else if (starts_with(n, "FMUL")) {
            Id r = m.op(OpFMul, tF, {F(get(ra)), F(opB(in, true))});
            if (bits(w, 48, 1)) r = fneg(r);
            const std::uint32_t scale = bits(w, 41, 3);
            if (scale) {
                static const float k[8] = {1.f, 0.5f, 0.25f, 0.125f, 8.f, 4.f, 2.f, 1.f};
                r = m.op(OpFMul, tF, {r, cf(k[scale])});
            }
            set(rd, U(fsat(flush_nan(r), bits(w, 50, 1))));
        } else if (n == "FADD32I") {
            const Id a = fmod(F(get(ra)), bits(w, 54, 1), bits(w, 56, 1));
            const Id b = fmod(F(imm32(w)), bits(w, 57, 1), bits(w, 53, 1));
            set(rd, U(flush_nan(m.op(OpFAdd, tF, {a, b}))));
        } else if (starts_with(n, "FADD")) {
            const Id a = fmod(F(get(ra)), bits(w, 46, 1), bits(w, 48, 1));
            const Id b = fmod(F(opB(in, true)), bits(w, 49, 1), bits(w, 45, 1));
            set(rd, U(fsat(flush_nan(m.op(OpFAdd, tF, {a, b})), bits(w, 50, 1))));
        } else if (starts_with(n, "FMNMX")) {
            const Id a = fmod(F(get(ra)), bits(w, 46, 1), bits(w, 48, 1));
            const Id b = fmod(F(opB(in, true)), bits(w, 49, 1), bits(w, 45, 1));
            const Id p = pred(bits(w, 39, 3), bits(w, 42, 1));
            set(rd, U(flush_nan(m.op(OpSelect, tF, {p, m.ext(tF, NMin, {a, b}), m.ext(tF, NMax, {a, b})}))));
        } else if (n == "MUFU") {
            Id a = fmod(F(get(ra)), bits(w, 46, 1), bits(w, 48, 1)), r;
            const Id is_nan = m.op(OpIsNan, tB, {a});
            const Id is_inf = m.op(OpIsInf, tB, {a});
            switch (bits(w, 20, 4)) {
                case 0:
                case 1: {
                    const Id bad = m.op(OpLogicalOr, tB, {is_nan, is_inf});
                    const Id safe_a = m.op(OpSelect, tF, {bad, cf(0.f), a});
                    const Id raw = m.ext(tF, bits(w, 20, 4) == 0 ? Cos : Sin, {safe_a});
                    r = m.op(OpSelect, tF, {bad, cf(0.f), flush_nan(raw)});
                    break;
                }
                case 2: {  // EX2: clamp exponent so -Inf -> 0 and huge exponents stay finite (no +Inf)
                    const Id clamped = m.ext(tF, NClamp, {a, cf(-126.f), cf(127.999f)});
                    const Id ex = m.ext(tF, Exp2, {m.op(OpSelect, tF, {is_nan, cf(0.f), clamped})});
                    r = m.op(OpSelect, tF, {is_nan, cf(0.f), flush_nan(ex)});
                    break;
                }
                case 3: {  // LG2: clamp <= 0 / NaN to finite -126.0 so 0 * LG2(0) never yields NaN
                    const Id nonpos = m.op(OpFOrdLessThanEqual, tB, {a, cf(0.f)});
                    const Id bad = m.op(OpLogicalOr, tB, {is_nan, nonpos});
                    const Id safe_a = m.op(OpSelect, tF, {m.op(OpLogicalOr, tB, {bad, is_inf}), cf(1.f), a});
                    const Id lg = flush_nan(m.ext(tF, Log2, {safe_a}));
                    r = m.op(OpSelect, tF, {bad, cf(-126.f), m.op(OpSelect, tF, {is_inf, cf(127.999f), lg})});
                    break;
                }
                case 4: {  // RCP: avoid +-Inf / NaN on +-0 or NaN while preserving sign for near-zero divisors
                    const Id abs_a = m.ext(tF, FAbs, {a});
                    const Id tiny = m.op(OpFOrdLessThan, tB, {abs_a, cf(1.17549435e-38f)});
                    const Id neg = m.op(OpFOrdLessThan, tB, {a, cf(0.f)});
                    const Id bad_zero = m.op(OpLogicalOr, tB, {is_nan, is_inf});
                    const Id safe_d = m.op(OpSelect, tF, {m.op(OpLogicalOr, tB, {bad_zero, tiny}), cf(1.f), a});
                    const Id quot = flush_nan(m.op(OpFDiv, tF, {cf(1.f), safe_d}));
                    const Id tiny_val = m.op(OpSelect, tF, {neg, cf(-1.0e30f), cf(1.0e30f)});
                    r = m.op(OpSelect, tF, {bad_zero, cf(0.f), m.op(OpSelect, tF, {tiny, tiny_val, quot})});
                    break;
                }
                case 5: {  // RSQ: finite 1e19 for 0/subnormal (1e19^2 fits in fp32), 0 for negative/NaN/Inf
                    const Id neg = m.op(OpFOrdLessThan, tB, {a, cf(0.f)});
                    const Id tiny = m.op(OpFOrdLessThanEqual, tB, {a, cf(1.17549435e-38f)});
                    const Id zero_out = m.op(OpLogicalOr, tB, {is_nan, m.op(OpLogicalOr, tB, {is_inf, neg})});
                    const Id safe_a = m.op(OpSelect, tF, {m.op(OpLogicalOr, tB, {zero_out, tiny}), cf(1.f), a});
                    const Id rsq = flush_nan(m.ext(tF, InverseSqrt, {safe_a}));
                    r = m.op(OpSelect, tF, {zero_out, cf(0.f), m.op(OpSelect, tF, {tiny, cf(1.0e19f), rsq})});
                    break;
                }
                case 8: {  // SQRT: clamp <= 0 / NaN -> 0, +Inf -> 1e19
                    const Id bad = m.op(OpLogicalOr, tB, {is_nan, m.op(OpFOrdLessThanEqual, tB, {a, cf(0.f)})});
                    const Id safe_a = m.op(OpSelect, tF, {m.op(OpLogicalOr, tB, {bad, is_inf}), cf(0.f), a});
                    const Id sq = flush_nan(m.ext(tF, Sqrt, {safe_a}));
                    r = m.op(OpSelect, tF, {bad, cf(0.f), m.op(OpSelect, tF, {is_inf, cf(1.0e19f), sq})});
                    break;
                }
                default: note("MUFU op " + std::to_string(bits(w, 20, 4))); r = flush_nan(a);
            }
            set(rd, U(fsat(r, bits(w, 50, 1))));
        } else if (starts_with(n, "RRO")) {
            set(rd, U(fmod(F(opB(in, true)), bits(w, 49, 1), bits(w, 45, 1))));
        } else if (starts_with(n, "FSETP")) {
            const Id a = fmod(F(get(ra)), bits(w, 7, 1), bits(w, 43, 1));
            const Id b = fmod(F(opB(in, true)), bits(w, 44, 1), bits(w, 6, 1));
            setp_pair(w, fcmp(bits(w, 48, 4), a, b));
        } else if (starts_with(n, "FSET")) {
            const Id a = fmod(F(get(ra)), bits(w, 54, 1), bits(w, 43, 1));
            const Id b = fmod(F(opB(in, true)), bits(w, 44, 1), bits(w, 53, 1));
            set(rd, set_result(w, fcmp(bits(w, 48, 4), a, b), bits(w, 52, 1)));
        } else if (starts_with(n, "ISETP")) {
            setp_pair(w, icmp(bits(w, 49, 3), bits(w, 48, 1), get(ra), opB(in, false)));
        } else if (starts_with(n, "ISET")) {
            set(rd, set_result(w, icmp(bits(w, 49, 3), bits(w, 48, 1), get(ra), opB(in, false)), bits(w, 44, 1)));
        } else if (n == "CSETP") {
            setp_pair(w, test_cc(bits(w, 8, 5)));
        } else if (n == "PSETP" || n == "PSET") {
            const Id pa = pred(bits(w, 12, 3), bits(w, 15, 1));
            const Id pb = pred(bits(w, 29, 3), bits(w, 32, 1));
            const Id r = bop(bits(w, 24, 2), pa, pb);
            if (n == "PSETP") setp_pair(w, r);
            else set(rd, set_result(w, r, bits(w, 44, 1)));
        } else if (starts_with(n, "IMNMX")) {
            const Id a = get(ra), b = opB(in, false);
            const bool sign = bits(w, 48, 1) != 0;
            const Id p = pred(bits(w, 39, 3), bits(w, 42, 1));
            set(rd, m.op(OpSelect, tU, {p, m.ext(tU, sign ? SMin : UMin, {a, b}), m.ext(tU, sign ? SMax : UMax, {a, b})}));
        } else if (starts_with(n, "IADD3_")) {
            Id a = get(ra), b = opB(in, false), c = get(bits(w, 39, 8));
            if (bits(w, 48, 1)) a = m.op(OpSNegate, tU, {a});
            if (bits(w, 49, 1)) b = m.op(OpSNegate, tU, {b});
            if (bits(w, 50, 1)) c = m.op(OpSNegate, tU, {c});
            const Id s1 = m.op(OpIAdd, tU, {a, b});
            const Id sum = m.op(OpIAdd, tU, {s1, c});
            if (bits(w, 47, 1)) {
                const Id c1 = m.op(OpULessThan, tB, {s1, a});
                const Id c2 = m.op(OpULessThan, tB, {sum, s1});
                write_cc_int(sum, m.op(OpLogicalOr, tB, {c1, c2}));
            }
            set(rd, sum);
        } else if (n == "MOV32I") {
            set(rd, imm32(w));
        } else if (starts_with(n, "MOV")) {
            set(rd, opB(in, false));
        } else if (starts_with(n, "SEL")) {
            set(rd, m.op(OpSelect, tU, {pred(bits(w, 39, 3), bits(w, 42, 1)), get(ra), opB(in, false)}));
        } else if (n == "IADD32I") {
            Id a = get(ra);
            if (bits(w, 56, 1)) a = m.op(OpSNegate, tU, {a});
            const Id b = imm32(w);
            const Id sum = m.op(OpIAdd, tU, {a, b});
            if (bits(w, 52, 1)) write_cc_int(sum, m.op(OpULessThan, tB, {sum, a}));
            set(rd, sum);
        } else if (starts_with(n, "IADD")) {
            Id a = get(ra), b = opB(in, false);
            if (bits(w, 49, 1)) a = m.op(OpSNegate, tU, {a});
            if (bits(w, 48, 1)) b = m.op(OpSNegate, tU, {b});
            const bool write_cc = bits(w, 47, 1), use_x = bits(w, 43, 1);
            Id sum = m.op(OpIAdd, tU, {a, b});
            Id carry = write_cc ? m.op(OpULessThan, tB, {sum, a}) : 0;
            if (use_x) {
                const Id cin = m.op(OpSelect, tU, {m.op(OpLoad, tB, {cc_cf}), cu(1), cu(0)});
                const Id sum2 = m.op(OpIAdd, tU, {sum, cin});
                if (write_cc) carry = m.op(OpLogicalOr, tB, {carry, m.op(OpULessThan, tB, {sum2, sum})});
                sum = sum2;
            }
            if (write_cc) write_cc_int(sum, carry);
            set(rd, sum);
        } else if (starts_with(n, "ISCADD")) {
            Id a = get(ra), b = opB(in, false);
            if (bits(w, 49, 1)) a = m.op(OpSNegate, tU, {a});
            if (bits(w, 48, 1)) b = m.op(OpSNegate, tU, {b});
            const Id sh = m.op(OpShiftLeftLogical, tU, {a, cu(bits(w, 39, 5))});
            const Id sum = m.op(OpIAdd, tU, {sh, b});
            if (bits(w, 47, 1)) write_cc_int(sum, m.op(OpULessThan, tB, {sum, sh}));
            set(rd, sum);
        } else if (starts_with(n, "LOP")) {
            const bool i32 = n == "LOP32I";
            Id a = get(ra), b = i32 ? imm32(w) : opB(in, false);
            if (bits(w, i32 ? 55 : 39, 1)) a = m.op(OpNot, tU, {a});
            if (bits(w, i32 ? 56 : 40, 1)) b = m.op(OpNot, tU, {b});
            Id r;
            switch (bits(w, i32 ? 53 : 41, 2)) {
                case 0: r = m.op(OpBitwiseAnd, tU, {a, b}); break;
                case 1: r = m.op(OpBitwiseOr, tU, {a, b}); break;
                case 2: r = m.op(OpBitwiseXor, tU, {a, b}); break;
                default: r = b;
            }
            if (!i32) {
                const std::uint32_t pdst = bits(w, 48, 3);
                if (pdst != PT) {
                    const std::uint32_t pm = bits(w, 44, 2);
                    Id pval = m.c_bool(false);
                    if (pm == 1) pval = m.c_bool(true);
                    else if (pm == 2) pval = m.op(OpIEqual, tB, {r, cu(0)});
                    else if (pm == 3) pval = m.op(OpINotEqual, tB, {r, cu(0)});
                    setp(pdst, pval);
                }
                if (bits(w, 47, 1)) write_cc_int(r);
            }
            set(rd, r);
        } else if (starts_with(n, "SHL") || starts_with(n, "SHR")) {
            const bool left = starts_with(n, "SHL"), arith = !left && bits(w, 48, 1);
            const Id a = get(ra), b = m.op(OpBitwiseAnd, tU, {opB(in, false), cu(0xff)});
            const Id big = m.op(OpUGreaterThanEqual, tB, {b, cu(32)});
            const Id sh = m.op(left ? OpShiftLeftLogical : arith ? OpShiftRightArithmetic : OpShiftRightLogical, tU,
                               {a, m.op(OpBitwiseAnd, tU, {b, cu(31)})});
            const Id over = arith ? m.op(OpShiftRightArithmetic, tU, {a, cu(31)}) : cu(0);
            set(rd, m.op(OpSelect, tU, {big, over, sh}));
        } else if (starts_with(n, "BFE")) {
            const Id b = opB(in, false);
            const Id pos = m.op(OpBitwiseAnd, tU, {b, cu(0xff)});
            Id len = m.op(OpBitwiseAnd, tU, {m.op(OpShiftRightLogical, tU, {b, cu(8)}), cu(0xff)});
            const Id p = m.ext(tU, 38 /* UMin */, {pos, cu(32)});
            len = m.ext(tU, 38, {len, m.op(OpISub, tU, {cu(32), p})});
            set(rd, m.op(bits(w, 48, 1) ? OpBitFieldSExtract : OpBitFieldUExtract, tU, {get(ra), p, len}));
        } else if (starts_with(n, "F2I")) {
            Id f = fmod(F(opB(in, true)), bits(w, 49, 1), bits(w, 45, 1));
            switch (bits(w, 39, 2)) {
                case 0: f = m.ext(tF, RoundEven, {f}); break;
                case 1: f = m.ext(tF, Floor, {f}); break;
                case 2: f = m.ext(tF, Ceil, {f}); break;
                default: f = m.ext(tF, Trunc, {f});
            }
            const std::uint32_t dsz = bits(w, 8, 2);
            const bool sign = bits(w, 12, 1);
            float lo = sign ? -2147483648.f : 0.f, hi = sign ? 2147483520.f : 4294967040.f;
            if (dsz == 0) lo = sign ? -128.f : 0.f, hi = sign ? 127.f : 255.f;
            else if (dsz == 1) lo = sign ? -32768.f : 0.f, hi = sign ? 32767.f : 65535.f;
            else if (dsz != 2) note("F2I destination size");
            f = m.ext(tF, FClamp, {f, cf(lo), cf(hi)});
            set(rd, sign ? m.op(OpBitcast, tU, {m.op(OpConvertFToS, tS, {f})}) : m.op(OpConvertFToU, tU, {f}));
        } else if (starts_with(n, "I2F")) {
            Id v = opB(in, false);
            const std::uint32_t size = bits(w, 10, 2), sel = bits(w, 41, 2);
            const bool sign = bits(w, 13, 1);
            if (size < 2) {
                const std::uint32_t width = size == 0 ? 8 : 16;
                v = m.op(sign ? OpBitFieldSExtract : OpBitFieldUExtract, tU, {v, cu(sel * width), cu(width)});
            } else if (size == 3) note("I2F 64-bit source");
            Id f = sign ? m.op(OpConvertSToF, tF, {S(v)}) : m.op(OpConvertUToF, tF, {v});
            set(rd, U(fmod(f, bits(w, 49, 1), bits(w, 45, 1))));
        } else if (starts_with(n, "I2I")) {
            Id v = opB(in, false);
            const std::uint32_t ssize = bits(w, 10, 2), dsize = bits(w, 8, 2), sel = bits(w, 41, 2);
            const bool ssign = bits(w, 13, 1), dsign = bits(w, 12, 1);
            if (ssize < 2) {
                const std::uint32_t width = ssize == 0 ? 8 : 16;
                v = m.op(ssign ? OpBitFieldSExtract : OpBitFieldUExtract, tU, {v, cu(sel * width), cu(width)});
            }
            if (bits(w, 49, 1)) v = m.ext(tU, SAbs, {v});
            if (bits(w, 45, 1)) v = m.op(OpSNegate, tU, {v});
            if (dsize < 2) {
                const std::uint32_t width = dsize == 0 ? 8 : 16;
                if (bits(w, 50, 1)) {  // saturate into the destination range
                    const std::int64_t hi = dsign ? (1 << (width - 1)) - 1 : (1 << width) - 1, lo = dsign ? -(1 << (width - 1)) : 0;
                    v = ssign ? m.ext(tU, SClamp, {v, cu(static_cast<std::uint32_t>(lo)), cu(static_cast<std::uint32_t>(hi))})
                              : m.ext(tU, UMin, {v, cu(static_cast<std::uint32_t>(hi))});
                }
                v = m.op(dsign ? OpBitFieldSExtract : OpBitFieldUExtract, tU, {v, cu(0), cu(width)});
            }
            if (bits(w, 47, 1)) write_cc_int(v);
            set(rd, v);
        } else if (starts_with(n, "F2F")) {
            Id f = fmod(F(opB(in, true)), bits(w, 49, 1), bits(w, 45, 1));
            if (bits(w, 42, 1)) {  // integer rounding (ROUND / FLOOR / CEIL / TRUNC)
                static const std::uint32_t ops[4] = {RoundEven, Floor, Ceil, Trunc};
                f = m.ext(tF, ops[bits(w, 39, 2)], {f});
            }
            set(rd, U(fsat(f, bits(w, 50, 1))));
        } else if (starts_with(n, "XMAD")) {
            const bool is_cr = (n == "XMAD_CR");
            const Id a = get(ra), b = opB(in, false), c = get(bits(w, 39, 8));
            const Id lo = cu(0xffff);
            const Id av = bits(w, 53, 1) ? m.op(OpShiftRightLogical, tU, {a, cu(16)}) : m.op(OpBitwiseAnd, tU, {a, lo});
            const bool hb = is_cr ? bits(w, 52, 1) : (!ends_with(n, "_IMM") && bits(w, 35, 1));
            const Id bv = hb ? m.op(OpShiftRightLogical, tU, {b, cu(16)}) : m.op(OpBitwiseAnd, tU, {b, lo});
            Id prod = m.op(OpIMul, tU, {av, bv});
            const bool psl = is_cr ? bits(w, 55, 1) : bits(w, 36, 1);
            if (psl) prod = m.op(OpShiftLeftLogical, tU, {prod, cu(16)});
            Id cv = c;
            const std::uint32_t mode = is_cr ? bits(w, 50, 2) : bits(w, 50, 3);
            switch (mode) {
                case 1: cv = m.op(OpBitwiseAnd, tU, {c, lo}); break;                         // CLO
                case 2: cv = m.op(OpShiftRightLogical, tU, {c, cu(16)}); break;              // CHI
                case 4: cv = m.op(OpIAdd, tU, {c, m.op(OpShiftLeftLogical, tU, {b, cu(16)})}); break;  // CBCC
                default: break;
            }
            Id r = m.op(OpIAdd, tU, {prod, cv});
            const bool mrg = is_cr ? bits(w, 56, 1) : bits(w, 37, 1);
            if (mrg) r = m.op(OpBitwiseOr, tU, {m.op(OpBitwiseAnd, tU, {r, lo}), m.op(OpShiftLeftLogical, tU, {b, cu(16)})});
            set(rd, r);
        } else if (n == "ALD") {
            const std::uint32_t addr = bits(w, 20, 10), count = bits(w, 47, 2) + 1;
            if (bits(w, 8, 8) != RZ) note("ALD with an index register");
            for (std::uint32_t i = 0; i < count; ++i) set(rd + i, load_attr(addr + i * 4));
        } else if (n == "AST") {
            const std::uint32_t addr = bits(w, 20, 10), count = bits(w, 47, 2) + 1;
            if (bits(w, 8, 8) != RZ) note("AST with an index register");
            for (std::uint32_t i = 0; i < count; ++i) store_attr(addr + i * 4, get(rd + i));
        } else if (n == "IPA") {
            const std::uint32_t addr = bits(w, 28, 10), mode = bits(w, 54, 2);
            Id v = load_attr(addr);
            if (addr >= 0x80 && (mode == 0 || mode == 1)) {  // perspective: undo the game's own correction
                builtin(frag_coord, 1, tV4f, 15);
                const Id fw = m.op(OpLoad, tF, {m.op(OpAccessChain, m.t_ptr(1, tF), {frag_coord, cu(3)})});
                Id f = m.op(OpFMul, tF, {F(v), fw});
                if (mode == 1) f = m.op(OpFMul, tF, {f, F(get(bits(w, 20, 8)))});
                v = U(f);
            }
            set(rd, U(fsat(F(v), bits(w, 51, 1))));
        } else if (n == "LDC") {
            const Id off = m.op(OpIAdd, tU, {get(ra), cu(static_cast<std::uint32_t>(sext(bits(w, 20, 16), 16)))});
            const std::uint32_t bank = bits(w, 36, 5), size = bits(w, 48, 3);
            set(rd, cbuf_dyn(bank, off));
            if (size == 5) set(rd + 1, cbuf_dyn(bank, m.op(OpIAdd, tU, {off, cu(4)})));
            else if (size != 4) note("LDC size " + std::to_string(size));
        } else if (n == "TEX") {
            tex(in);
        } else if (n == "TEXS") {
            texs(in);
        } else if (n == "TLD4") {
            tld4(in);
        } else if (n == "TLD4S") {
            tld4s(in);
        } else if (n == "TXQ") {
            txq(in);
        } else if (n == "TMML") {
            tmml(in);
        } else if (n == "S2R") {
            set(rd, cu(0));
            note("S2R special register " + std::to_string(bits(w, 20, 8)));
        } else if (n == "LDL" || n == "STL") {
            const std::uint32_t size = bits(w, 48, 3);
            const std::uint32_t words = size == 6 ? 4u : size == 5 ? 2u : 1u;
            const std::int32_t imm = sext(bits(w, 20, 24), 24);
            const Id byte_off = m.op(OpIAdd, tU, {get(ra), cu(static_cast<std::uint32_t>(imm))});
            const Id word_off = m.op(OpShiftRightLogical, tU, {byte_off, cu(2)});
            for (std::uint32_t k = 0; k < words; ++k) {
                const Id idx = m.op(OpBitwiseAnd, tU, {k ? m.op(OpIAdd, tU, {word_off, cu(k)}) : word_off, cu(511)});
                const Id p = m.op(OpAccessChain, tPfU, {lmem, idx});
                if (n == "LDL") set(rd + k, m.op(OpLoad, tU, {p}));
                else m.op0(OpStore, {p, get(rd + k)});
            }
        } else if (n == "LDG") {
            const std::uint32_t size = bits(w, 48, 3);
            const std::int32_t imm = sext(bits(w, 20, 24), 24);
            const Id lo = get(ra), hi = get(ra + 1);
            const Id off_lo = cu(static_cast<std::uint32_t>(imm));
            const Id off_hi = cu(imm < 0 ? 0xFFFFFFFFu : 0u);
            const Id new_lo = m.op(OpIAdd, tU, {lo, off_lo});
            const Id carry = m.op(OpSelect, tU, {m.op(OpULessThan, tB, {new_lo, lo}), cu(1), cu(0)});
            const Id new_hi = m.op(OpIAdd, tU, {m.op(OpIAdd, tU, {hi, off_hi}), carry});
            // Real Vulkan BDAs on desktop GPUs can have hi == 0 (e.g. 0x06f60000 on NVIDIA), while null + small
            // offset has hi == 0 && lo < 0x100000 and untranslated synthetic NVN VAs live at 0x5'0000'0000..0x5'ffff'ffff.
            const Id non_null = m.op(OpLogicalOr, tB,
                                     {m.op(OpINotEqual, tB, {new_hi, cu(0)}),
                                      m.op(OpUGreaterThanEqual, tB, {new_lo, cu(0x100000u)})});
            const Id ok = m.op(OpLogicalAnd, tB, {non_null, m.op(OpINotEqual, tB, {new_hi, cu(5)})});
            const Id then_b = m.id(), else_b = m.id(), after_b = m.id();
            m.op0(OpSelectionMerge, {after_b, 0});
            m.op0(OpBranchConditional, {ok, then_b, else_b});
            m.label(then_b);
            const Id tV2u = m.t_vec(tU, 2);
            const Id addr = m.op(OpCompositeConstruct, tV2u, {new_lo, new_hi});
            if (size == 4) {
                const Id ptr = m.op(OpBitcast, m.t_ptr(5349, tU), {addr});
                set(rd, m.op(OpLoad, tU, {ptr, 2 /* Aligned */, 4}));
            } else if (size == 5) {
                const Id ptr = m.op(OpBitcast, m.t_ptr(5349, tV2u), {addr});
                const Id v = m.op(OpLoad, tV2u, {ptr, 2, 8});
                set(rd, m.op(OpCompositeExtract, tU, {v, 0}));
                set(rd + 1, m.op(OpCompositeExtract, tU, {v, 1}));
            } else if (size == 6) {
                const Id ptr = m.op(OpBitcast, m.t_ptr(5349, tV4u), {addr});
                const Id v = m.op(OpLoad, tV4u, {ptr, 2, 16});
                for (std::uint32_t k = 0; k < 4; ++k) set(rd + k, m.op(OpCompositeExtract, tU, {v, k}));
            } else {
                note("LDG size " + std::to_string(size));
            }
            m.op0(OpBranch, {after_b});
            m.label(else_b);
            set(rd, cu(0));
            if (size >= 5) set(rd + 1, cu(0));
            if (size == 6) set(rd + 2, cu(0)), set(rd + 3, cu(0));
            m.op0(OpBranch, {after_b});
            m.label(after_b);
        } else if (n == "LD") {
            const std::uint32_t size = bits(w, 48, 3);
            set(rd, cu(0));
            if (size >= 5) set(rd + 1, cu(0));
            if (size == 6) set(rd + 2, cu(0)), set(rd + 3, cu(0));
            note("global memory load (reads 0)");
        } else if (n == "NOP" || n == "DEPBAR" || n == "BAR" || n == "MEMBAR") {
        } else {
            note("instruction " + std::string(n));
        }
    }

    // ---- program --------------------------------------------------------------------------------------------------
    bool run(const std::uint8_t* code, std::size_t size, std::vector<std::uint32_t>& out) {
        const std::vector<Instr> prog = decode(code, size);
        if (prog.empty()) return io.notes.push_back("empty program"), false;
        std::uint32_t sph[20];
        std::memcpy(sph, code + kNvnHeaderSize, sizeof sph);
        bool has_ldg = false, has_lmem = false;
        for (const Instr& in : prog) {  // flat inputs and texture dims must be known before declarations
            if (in.name == "IPA" && bits(in.w, 54, 2) >= 2 && bits(in.w, 28, 10) >= 0x80)
                io.flat_inputs |= 1u << ((bits(in.w, 28, 10) - 0x80) / 16);
            if (in.name == "LDG") has_ldg = true;
            if (in.name == "LDL" || in.name == "STL") has_lmem = true;
            const std::uint32_t s = tid_to_slot(bits(in.w, 36, 13));
            if (s < kMaxTexSlots && slot_dim[s] == TexDim::None) {
                if (in.name == "TEX" || in.name == "TMML" || in.name == "TLD4") slot_dim[s] = tex_dim_from_maxwell(bits(in.w, 28, 3));
                else if (in.name == "TEXS") slot_dim[s] = tex_dim_from_texs(bits(in.w, 53, 4));
            }
        }

        m.capability(1);  // Shader
        if (has_ldg) {
            m.capability(5347);  // PhysicalStorageBufferAddresses
            m.extension("SPV_KHR_physical_storage_buffer");
            m.set_addressing_model(5348);  // PhysicalStorageBuffer64
        }
        tVoid = m.t_void(), tB = m.t_bool(), tU = m.t_u32(), tS = m.t_s32(), tF = m.t_f32();
        tV4f = m.t_vec(tF, 4), tV4u = m.t_vec(tU, 4), tV4s = m.t_vec(tS, 4), tV3f = m.t_vec(tF, 3), tV2f = m.t_vec(tF, 2);
        tPfU = m.t_ptr(7, tU), tPfB = m.t_ptr(7, tB);
        {  // UBO block type shared by all banks: struct { uvec4 d[4096]; }
            const Id arr = m.t_array(tV4u, 4096);
            m.decorate(arr, 6, {16});  // ArrayStride
            ubo_type = m.t_struct({arr});
            m.decorate(ubo_type, 2);  // Block
            m.member_decorate(ubo_type, 0, 35, {0});  // Offset 0
        }
        tStack = m.t_array(tU, 16);
        const Id tPfStack = m.t_ptr(7, tStack);
        tPfStackElem = tPfU;
        if (has_lmem) tPfLmem = m.t_ptr(7, m.t_array(tU, 512));

        // Varyings the paired stage expects must exist even if this VS never writes them.
        if (opt.stage == Stage::Vertex)
            for (std::uint32_t l = 0; l < 32; ++l)
                if (opt.force_outputs >> l & 1) out_var(l);
        if (opt.stage == Stage::Fragment) {
            const std::uint32_t omap = sph[18];
            for (std::uint32_t rt = 0; rt < 8; ++rt)
                if (omap >> (rt * 4) & 0xf) {
                    color_out[rt] = m.global(m.t_ptr(3, tV4f), 3);
                    m.decorate(color_out[rt], 30, {rt});
                    interface.push_back(color_out[rt]);
                    io.color_outputs |= 1u << rt;
                }
            if (sph[19] & 2) {
                frag_depth = m.global(m.t_ptr(3, tF), 3);
                m.decorate(frag_depth, 11, {22});  // FragDepth
                interface.push_back(frag_depth);
            }
        }

        // Basic blocks: leaders are the first instruction, branch / SSY / PBK targets, and what follows a jump.
        std::set<std::uint32_t> leaders{prog.front().idx};
        for (const Instr& in : prog) {
            if (in.name == "BRA" || in.name == "SSY" || in.name == "PBK") leaders.insert(branch_target(in));
            if (in.name == "BRA" || in.name == "EXIT" || in.name == "SYNC" || in.name == "BRK" || in.name == "KIL")
                leaders.insert(next_instr(in.idx));
        }
        std::map<std::uint32_t, std::size_t> at;  // word index -> position in prog
        for (std::size_t i = 0; i < prog.size(); ++i) at[prog[i].idx] = i;
        std::vector<std::uint32_t> blocks;
        for (std::uint32_t l : leaders)
            if (at.count(l)) blocks.push_back(l);
        std::map<std::uint32_t, std::uint32_t> case_of;  // leader -> case number
        for (std::size_t b = 0; b < blocks.size(); ++b) case_of[blocks[b]] = static_cast<std::uint32_t>(b);
        exit_case = static_cast<std::uint32_t>(blocks.size());
        auto case_for = [&](std::uint32_t idx) {
            const auto it = case_of.find(idx);
            return it == case_of.end() ? exit_case : it->second;
        };

        fn = m.id();
        const Id entry = m.id(), header = m.id(), body = m.id(), swm = m.id(), cont = m.id(), merge = m.id();
        m.label(entry);
        pc = m.local(tPfU), done = m.local(tPfB), steps = m.local(tPfU);
        cc_zf = m.local(tPfB), cc_sf = m.local(tPfB), cc_cf = m.local(tPfB), cc_of = m.local(tPfB);
        ssy_stack = m.local(tPfStack), ssy_sp = m.local(tPfU), pbk_stack = m.local(tPfStack), pbk_sp = m.local(tPfU);
        if (has_lmem) lmem = m.local(tPfLmem);
        m.op0(OpStore, {pc, cu(0)});
        m.op0(OpStore, {done, m.c_bool(false)});
        m.op0(OpStore, {steps, cu(0)});
        m.op0(OpStore, {cc_zf, m.c_bool(false)});
        m.op0(OpStore, {cc_sf, m.c_bool(false)});
        m.op0(OpStore, {cc_cf, m.c_bool(false)});
        m.op0(OpStore, {cc_of, m.c_bool(false)});
        m.op0(OpStore, {ssy_sp, cu(0)});
        m.op0(OpStore, {pbk_sp, cu(0)});
        if (opt.stage == Stage::Vertex) {  // defined values for everything we declare as output
            builtin(position, 3, tV4f, 0);
            const Id z = m.op(OpCompositeConstruct, tV4f, {cf(0.f), cf(0.f), cf(0.f), cf(1.f)});
            m.op0(OpStore, {position, z});
            if (opt.write_point_size) {
                builtin(point_size, 3, tF, 1);  // BuiltIn PointSize
                m.op0(OpStore, {point_size, cf(1.f)});
            }
            for (std::uint32_t l = 0; l < 32; ++l)
                if (out_vars[l]) m.op0(OpStore, {out_vars[l], z});
        }
        m.op0(OpBranch, {header});
        m.label(header);
        m.op0(OpLoopMerge, {merge, cont, 0});
        m.op0(OpBranch, {body});
        m.label(body);
        const Id pcv = m.op(OpLoad, tU, {pc});
        std::vector<Id> labels(blocks.size() + 1);
        for (Id& l : labels) l = m.id();
        std::vector<std::uint32_t> sw{pcv, swm};
        for (std::uint32_t c = 0; c < labels.size(); ++c) sw.push_back(c), sw.push_back(labels[c]);
        m.op0(OpSelectionMerge, {swm, 0});
        m.op0(OpSwitch, sw);

        for (std::size_t b = 0; b < blocks.size(); ++b) {
            m.label(labels[b]);
            const std::size_t first = at[blocks[b]];
            const std::size_t last = b + 1 < blocks.size() ? at[blocks[b + 1]] : prog.size();
            Id next = cu(b + 1 < blocks.size() ? static_cast<std::uint32_t>(b + 1) : exit_case);
            bool ended = false;
            for (std::size_t i = first; i < last && !ended; ++i) {
                const Instr& in = prog[i];
                const std::uint32_t pg = bits(in.w, 16, 3);
                const bool pneg = bits(in.w, 19, 1);
                if (pg == PT && pneg) continue;  // never executes
                const bool always = pg == PT;
                const std::string_view n = in.name;
                const std::uint32_t fall = case_for(next_instr(in.idx));
                if (n == "BRA" || n == "EXIT" || n == "SYNC" || n == "BRK") {
                    if (bits(in.w, 0, 5) != 0xf) note(std::string(n) + " with a condition code");
                    Id target, pop_sp = 0, stack_sp = 0;
                    if (n == "BRA") target = cu(case_for(branch_target(in)));
                    else if (n == "EXIT") target = cu(exit_case);
                    else {  // pop the reconvergence point
                        const Id stack = n == "SYNC" ? ssy_stack : pbk_stack;
                        stack_sp = n == "SYNC" ? ssy_sp : pbk_sp;
                        const Id sp = m.op(OpLoad, tU, {stack_sp});
                        pop_sp = m.op(OpISub, tU, {sp, cu(1)});
                        const Id idx = m.op(OpBitwiseAnd, tU, {pop_sp, cu(15)});
                        target = m.op(OpLoad, tU, {m.op(OpAccessChain, tPfStackElem, {stack, idx})});
                    }
                    if (always) {
                        if (pop_sp) m.op0(OpStore, {stack_sp, pop_sp});
                        next = target;
                    } else {
                        const Id p = pred(pg, pneg);
                        if (pop_sp)
                            m.op0(OpStore, {stack_sp, m.op(OpSelect, tU, {p, pop_sp, m.op(OpLoad, tU, {stack_sp})})});
                        next = m.op(OpSelect, tU, {p, target, cu(fall)});
                    }
                    ended = true;
                    continue;
                }
                if (n == "SSY" || n == "PBK") {  // push a reconvergence point (SSY/PBK have no predicate field at [19:16])
                    const Id stack = n == "SSY" ? ssy_stack : pbk_stack, spv = n == "SSY" ? ssy_sp : pbk_sp;
                    const Id sp = m.op(OpLoad, tU, {spv});
                    m.op0(OpStore, {m.op(OpAccessChain, tPfStackElem, {stack, m.op(OpBitwiseAnd, tU, {sp, cu(15)})}),
                                    cu(case_for(branch_target(in)))});
                    m.op0(OpStore, {spv, m.op(OpIAdd, tU, {sp, cu(1)})});
                    continue;
                }
                if (n == "KIL") {
                    if (opt.stage != Stage::Fragment) continue;
                    const Id kill = m.id(), after = m.id(), p = pred(pg, pneg);
                    m.op0(OpSelectionMerge, {after, 0});
                    m.op0(OpBranchConditional, {p, kill, after});
                    m.label(kill);
                    m.op0(OpKill, {});
                    m.label(after);
                    ended = true;  // KIL ends its block (the leader after it starts the next case)
                    continue;
                }
                if (always) {
                    emit(in);
                } else {
                    const Id then = m.id(), after = m.id(), p = pred(pg, pneg);
                    m.op0(OpSelectionMerge, {after, 0});
                    m.op0(OpBranchConditional, {p, then, after});
                    m.label(then);
                    emit(in);
                    m.op0(OpBranch, {after});
                    m.label(after);
                }
            }
            m.op0(OpStore, {pc, next});
            m.op0(OpBranch, {swm});
        }
        // Exit case: fragment colour outputs from the registers (per the SPH output map), then leave the loop.
        m.label(labels.back());
        if (opt.stage == Stage::Fragment) {
            std::uint32_t reg = 0;
            for (std::uint32_t rt = 0; rt < 8; ++rt) {
                const std::uint32_t mask = sph[18] >> (rt * 4) & 0xf;
                if (!mask) continue;
                Id c[4] = {cf(0.f), cf(0.f), cf(0.f), cf(1.f)};
                for (std::uint32_t k = 0; k < 4; ++k) {
                    if (mask >> k & 1) {
                        const Id v = F(get(reg++));
                        const Id clamped = m.ext(tF, NClamp, {v, cf(-65000.f), cf(65000.f)});
                        c[k] = m.op(OpSelect, tF, {m.op(OpIsNan, tB, {clamped}), cf(0.f), clamped});
                    }
                }
                m.op0(OpStore, {color_out[rt], m.op(OpCompositeConstruct, tV4f, {c[0], c[1], c[2], c[3]})});
            }
            if (frag_depth) {
                const Id d = F(get(reg + 1));
                const Id clamped_d = m.ext(tF, NClamp, {d, cf(0.f), cf(1.f)});
                const Id safe_d = m.op(OpSelect, tF, {m.op(OpIsNan, tB, {clamped_d}), cf(0.f), clamped_d});
                m.op0(OpStore, {frag_depth, safe_d});
            }
        } else if (opt.depth_minus_w) {  // z' = (z + w) / 2
            const Id pz = m.op(OpAccessChain, m.t_ptr(3, tF), {position, cu(2)});
            const Id pw = m.op(OpAccessChain, m.t_ptr(3, tF), {position, cu(3)});
            const Id z = m.op(OpLoad, tF, {pz}), w = m.op(OpLoad, tF, {pw});
            m.op0(OpStore, {pz, m.op(OpFMul, tF, {m.op(OpFAdd, tF, {z, w}), cf(0.5f)})});
        }
        m.op0(OpStore, {done, m.c_bool(true)});
        m.op0(OpBranch, {swm});

        m.label(swm);
        m.op0(OpBranch, {cont});
        m.label(cont);
        {
            const Id stp = m.op(OpIAdd, tU, {m.op(OpLoad, tU, {steps}), cu(1)});
            m.op0(OpStore, {steps, stp});
            const Id leave = m.op(OpLogicalOr, tB, {m.op(OpLoad, tB, {done}), m.op(OpUGreaterThanEqual, tB, {stp, cu(65536)})});
            m.op0(OpBranchConditional, {leave, merge, header});
        }
        m.label(merge);
        m.op0(OpReturn, {});

        m.entry(opt.stage == Stage::Fragment ? 4 : 0, fn, "main", interface);
        if (opt.stage == Stage::Fragment) {
            m.exec_mode(fn, 7);                     // OriginUpperLeft
            if (frag_depth) m.exec_mode(fn, 12);    // DepthReplacing
        }
        out = m.finish(fn);
        return true;
    }
};

}  // namespace

bool translate(const std::uint8_t* code, std::size_t size, const TranslateOptions& opt, std::vector<std::uint32_t>& spirv,
               ShaderIO& io) {
    io = {};
    Translator t(opt, io);
    return t.run(code, size, spirv);
}

ShaderIO scan(const std::uint8_t* code, std::size_t size, Stage stage) {
    ShaderIO io;
    for (const Instr& in : decode(code, size)) {
        const std::uint32_t addr = bits(in.w, in.name == "IPA" ? 28 : 20, 10);
        if ((in.name == "AST" && stage == Stage::Vertex) || (in.name == "IPA" && stage == Stage::Fragment))
            if (addr >= 0x80 && addr < 0x280) (stage == Stage::Vertex ? io.outputs : io.inputs) |= 1u << ((addr - 0x80) / 16);
        if (in.name == "ALD" && addr >= 0x80 && addr < 0x280) io.inputs |= 1u << ((addr - 0x80) / 16);
        if (stage == Stage::Fragment && (in.name == "IPA" || in.name == "ALD") && addr >= 0x70 && addr < 0x78)
            io.reads_frag_coord = true;
    }
    return io;
}

}  // namespace armsvr::shader

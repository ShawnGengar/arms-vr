// NVN state objects and shader programs, host side only (nothing is translated to Vulkan yet):
//  - blend / color / channel-mask / multisample / polygon / depth-stencil / vertex attrib / vertex stream /
//    texture-view state objects: setters keep their arguments, getters read the matching setter back;
//  - programs: nvnProgramSetShaders keeps the (GPU address, control section) of each Maxwell stage and counts them;
//  - the statistics line (programs, recorded and submitted commands, draws) printed by log_stats().
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <unordered_map>
#include <vector>

#include "gfx/nvn/nvn_internal.h"
#include "gfx/nvn/nvn_shim.h"
#include "gfx/shader/maxwell_decode.h"

namespace armsvr {
namespace nvn {

Stats& stats() {
    static Stats s;
    return s;
}

void log_stats(const char* why) {
    const Stats& s = stats();
    log("nvn stats (%s): %llu programs (%llu stages); recorded %llu commands (%llu draws, %llu dispatches) in %llu lists; "
        "submitted %llu lists = %llu commands (%llu draws, %llu dispatches); %llu texture uploads; %llu presents; %llu pool/buffer maps",
        why, static_cast<unsigned long long>(s.programs), static_cast<unsigned long long>(s.stages),
        static_cast<unsigned long long>(s.recorded_commands), static_cast<unsigned long long>(s.recorded_draws),
        static_cast<unsigned long long>(s.recorded_dispatches), static_cast<unsigned long long>(s.lists),
        static_cast<unsigned long long>(s.submits), static_cast<unsigned long long>(s.submitted_commands),
        static_cast<unsigned long long>(s.submitted_draws), static_cast<unsigned long long>(s.submitted_dispatches),
        static_cast<unsigned long long>(s.texture_uploads), static_cast<unsigned long long>(s.presents), static_cast<unsigned long long>(s.map_calls));
}

namespace {

std::uint8_t clamp_u8(std::uint64_t v) { return v <= 0xFEu ? static_cast<std::uint8_t>(v) : 0xFFu; }

StateSnapshot parse_state_map(const StateMap& map) {
    StateSnapshot s{};
    for (const auto& [k, v] : map) {
        const std::string_view sv(k);
        if (sv == "nvnBlendStateSetBlendTarget") {
            s.blend.target = static_cast<std::uint8_t>(v.x[0] & 7u);
        } else if (sv == "nvnBlendStateSetBlendFunc") {
            s.blend.src_c = clamp_u8(v.x[0]);
            s.blend.dst_c = clamp_u8(v.x[1]);
            s.blend.src_a = clamp_u8(v.x[2]);
            s.blend.dst_a = clamp_u8(v.x[3]);
        } else if (sv == "nvnBlendStateSetBlendEquation") {
            s.blend.op_c = clamp_u8(v.x[0]);
            s.blend.op_a = clamp_u8(v.x[1]);
        } else if (sv.rfind("nvnColorStateSetBlendEnable#", 0) == 0 && sv.size() == 29) {
            const unsigned idx = static_cast<unsigned>(sv[28] - '0');
            if (idx < 8) {
                if (v.x[1] != 0) s.color.blend_enable_mask |= static_cast<std::uint8_t>(1u << idx);
                else s.color.blend_enable_mask &= static_cast<std::uint8_t>(~(1u << idx));
            }
        } else if (sv.rfind("nvnChannelMaskStateSetChannelMask#", 0) == 0 && sv.size() == 35) {
            const unsigned idx = static_cast<unsigned>(sv[34] - '0');
            if (idx < 8) {
                s.channel_mask.write_mask[idx] =
                    static_cast<std::uint8_t>((v.x[1] ? 1u : 0u) | (v.x[2] ? 2u : 0u) | (v.x[3] ? 4u : 0u) | (v.x[4] ? 8u : 0u));
            }
        } else if (sv == "nvnDepthStencilStateSetDepthTestEnable") {
            s.depth_stencil.depth_test = v.x[0] != 0 ? 1 : 0;
        } else if (sv == "nvnDepthStencilStateSetDepthWriteEnable") {
            s.depth_stencil.depth_write = v.x[0] != 0 ? 1 : 0;
        } else if (sv == "nvnDepthStencilStateSetDepthFunc") {
            s.depth_stencil.depth_func = clamp_u8(v.x[0]);
        } else if (sv == "nvnDepthStencilStateSetStencilTestEnable") {
            s.depth_stencil.stencil_test = v.x[0] != 0 ? 1 : 0;
        } else if (sv == "nvnDepthStencilStateSetStencilOp#0") {
            s.depth_stencil.front_fail = clamp_u8(v.x[1]);
            s.depth_stencil.front_dfail = clamp_u8(v.x[2]);
            s.depth_stencil.front_pass = clamp_u8(v.x[3]);
        } else if (sv == "nvnDepthStencilStateSetStencilOp#1") {
            s.depth_stencil.back_fail = clamp_u8(v.x[1]);
            s.depth_stencil.back_dfail = clamp_u8(v.x[2]);
            s.depth_stencil.back_pass = clamp_u8(v.x[3]);
        } else if (sv == "nvnDepthStencilStateSetStencilFunc#0") {
            s.depth_stencil.front_func = clamp_u8(v.x[1]);
        } else if (sv == "nvnDepthStencilStateSetStencilFunc#1") {
            s.depth_stencil.back_func = clamp_u8(v.x[1]);
        } else if (sv == "nvnPolygonStateSetCullFace") {
            s.polygon.cull_face = clamp_u8(v.x[0]);
        } else if (sv == "nvnPolygonStateSetFrontFace") {
            s.polygon.front_face = clamp_u8(v.x[0]);
        } else if (sv == "nvnPolygonStateSetPolygonOffsetEnables") {
            s.polygon.poly_offset_enables = static_cast<std::uint8_t>(v.x[0] & 0x7u);
        } else if (sv == "nvnVertexAttribStateSetFormat") {
            s.vattrib.format = static_cast<std::uint32_t>(v.x[0]);
            s.vattrib.offset = static_cast<std::uint32_t>(v.x[1]);
        } else if (sv == "nvnVertexAttribStateSetStreamIndex") {
            s.vattrib.stream = static_cast<std::uint32_t>(v.x[0]);
        } else if (sv == "nvnVertexStreamStateSetStride") {
            s.vstream.stride = static_cast<std::uint32_t>(v.x[0]);
        } else if (sv == "nvnVertexStreamStateSetDivisor") {
            s.vstream.divisor = static_cast<std::uint32_t>(v.x[0]);
        }
    }
    return s;
}

struct StateEntry {
    StateMap map;
    mutable std::shared_ptr<const StateSnapshot> cached;
    std::shared_ptr<const StateSnapshot> snap() const {
        if (!cached) cached = std::make_shared<const StateSnapshot>(parse_state_map(map));
        return cached;
    }
};
std::unordered_map<GuestAddr, StateEntry> g_states;
constexpr const char* kFamilies[] = {"BlendState",       "ColorState",        "ChannelMaskState", "MultisampleState", "PolygonState",
                                     "DepthStencilState", "VertexAttribState", "VertexStreamState"};

constexpr std::uint32_t kTexViewMagic = 0x4E564E56u;  // "NVNV"
struct PackedTextureView {
    std::uint32_t magic = kTexViewMagic;
    std::uint32_t mask = 0;  // bit 0: levels, 1: layers, 2: format, 3: swizzle, 4: ds_mode, 5: target
    std::uint32_t base_level = 0, num_levels = 0;
    std::uint32_t min_layer = 0, num_layers = 0;
    std::uint32_t format = 0;
    std::uint8_t swizzle[4] = {2, 3, 4, 5};
    std::uint32_t ds_mode = 0;
    std::uint32_t target = 0;
};
static_assert(sizeof(PackedTextureView) == 40);

bool read_tex_view(GuestMemory& m, GuestAddr obj, PackedTextureView& out) {
    out = PackedTextureView{};
    if (!obj || !m.contains(obj, sizeof out)) return false;
    PackedTextureView tmp;
    std::memcpy(&tmp, m.host(obj), sizeof tmp);
    if (tmp.magic != kTexViewMagic) return false;
    out = tmp;
    return true;
}

void write_tex_view(GuestMemory& m, GuestAddr obj, const PackedTextureView& v) {
    if (obj && m.contains(obj, sizeof v)) std::memcpy(m.host(obj), &v, sizeof v);
}

void texture_view_call(GuestContext& c, GuestMemory& m, const std::string& name) {
    const std::string verb = name.substr(14);  // after "nvnTextureView"
    auto wr32 = [&](GuestAddr p, std::uint32_t v) {
        if (p && m.contains(p, 4)) m.write<std::uint32_t>(p, v);
    };
    if (verb == "SetDefaults") {
        write_tex_view(m, c.x[0], PackedTextureView{});
        return;
    }
    if (verb == "Compare") {
        PackedTextureView a, b;
        read_tex_view(m, c.x[0], a);
        read_tex_view(m, c.x[1], b);
        c.x[0] = (std::memcmp(&a, &b, sizeof a) == 0);
        return;
    }
    PackedTextureView pv;
    read_tex_view(m, c.x[0], pv);
    if (verb == "SetLevels") {
        pv.base_level = static_cast<std::uint32_t>(c.x[1]);
        pv.num_levels = static_cast<std::uint32_t>(c.x[2]);
        pv.mask |= 1u << 0;
        write_tex_view(m, c.x[0], pv);
    } else if (verb == "SetLayers") {
        pv.min_layer = static_cast<std::uint32_t>(c.x[1]);
        pv.num_layers = static_cast<std::uint32_t>(c.x[2]);
        pv.mask |= 1u << 1;
        write_tex_view(m, c.x[0], pv);
    } else if (verb == "SetFormat") {
        pv.format = static_cast<std::uint32_t>(c.x[1]);
        pv.mask |= 1u << 2;
        write_tex_view(m, c.x[0], pv);
    } else if (verb == "SetSwizzle") {
        for (int k = 0; k < 4; ++k) pv.swizzle[k] = static_cast<std::uint8_t>(c.x[1 + k] & 7u);
        pv.mask |= 1u << 3;
        write_tex_view(m, c.x[0], pv);
    } else if (verb == "SetDepthStencilMode") {
        pv.ds_mode = static_cast<std::uint32_t>(c.x[1]);
        pv.mask |= 1u << 4;
        write_tex_view(m, c.x[0], pv);
    } else if (verb == "SetTarget") {
        pv.target = static_cast<std::uint32_t>(c.x[1]);
        pv.mask |= 1u << 5;
        write_tex_view(m, c.x[0], pv);
    } else if (verb == "GetLevels") {
        const bool has = (pv.mask & 1u) != 0;
        if (has) wr32(c.x[1], pv.base_level), wr32(c.x[2], pv.num_levels);
        c.x[0] = has;
    } else if (verb == "GetLayers") {
        const bool has = (pv.mask & 2u) != 0;
        if (has) wr32(c.x[1], pv.min_layer), wr32(c.x[2], pv.num_layers);
        c.x[0] = has;
    } else if (verb == "GetFormat") {
        const bool has = (pv.mask & 4u) != 0;
        if (has) wr32(c.x[1], pv.format);
        c.x[0] = has;
    } else if (verb == "GetSwizzle") {
        const bool has = (pv.mask & 8u) != 0;
        for (int k = 0; k < 4; ++k) wr32(c.x[1 + k], pv.swizzle[k]);
        c.x[0] = has;
    } else if (verb == "GetDepthStencilMode") {
        const bool has = (pv.mask & 16u) != 0;
        if (has) wr32(c.x[1], pv.ds_mode);
        c.x[0] = has;
    } else if (verb == "GetTarget") {
        const bool has = (pv.mask & 32u) != 0;
        if (has) wr32(c.x[1], pv.target);
        c.x[0] = has;
    }
}

// name = "nvn" + family + (SetDefaults | Set<X> | Get<X> | Compare)
void state_call(GuestContext& c, GuestMemory& m, const std::string& name) {
    std::size_t fam = 0;
    for (const char* f : kFamilies)
        if (name.compare(3, std::strlen(f), f) == 0) fam = std::strlen(f);
    const std::string verb = name.substr(3 + fam);
    if (verb == "Compare") {
        const bool same = g_states[c.x[0]].map == g_states[c.x[1]].map;
        c.x[0] = same;
    } else if (verb == "SetDefaults") {
        auto& entry = g_states[c.x[0]];
        entry.map.clear();
        entry.cached.reset();
    } else if (verb.compare(0, 3, "Set") == 0) {
        auto& entry = g_states[c.x[0]];
        entry.cached.reset();
        std::string key = name;
        if (name == "nvnChannelMaskStateSetChannelMask" || name == "nvnColorStateSetBlendEnable") {
            key += "#" + std::to_string(c.x[1] & 7);
        } else if (name == "nvnDepthStencilStateSetStencilFunc" || name == "nvnDepthStencilStateSetStencilOp") {
            const std::uint64_t face = c.x[1];
            if (face & 1) entry.map[name + "#0"] = StateArgs{{c.x[1], c.x[2], c.x[3], c.x[4], c.x[5]}, {c.v[0].lo, c.v[1].lo}};
            if (face & 2) entry.map[name + "#1"] = StateArgs{{c.x[1], c.x[2], c.x[3], c.x[4], c.x[5]}, {c.v[0].lo, c.v[1].lo}};
            return;
        }
        entry.map[key] = StateArgs{{c.x[1], c.x[2], c.x[3], c.x[4], c.x[5]}, {c.v[0].lo, c.v[1].lo}};
    } else if (verb.compare(0, 3, "Get") == 0) {
        // Single-value getters return what the setter stored; getters that fill output pointers write them when needed.
        const StateMap& s = g_states[c.x[0]].map;
        const std::string field = verb.substr(3);
        const std::string base = "nvn" + name.substr(3, fam) + "Set" + field;
        if (name == "nvnColorStateGetBlendEnable") {
            const auto it = s.find(base + "#" + std::to_string(c.x[1] & 7));
            c.x[0] = it == s.end() ? 0 : it->second.x[1];
        } else if (name == "nvnChannelMaskStateGetChannelMask") {
            const auto it = s.find(base + "#" + std::to_string(c.x[1] & 7));
            const GuestAddr ptrs[4] = {c.x[2], c.x[3], c.x[4], c.x[5]};
            for (int k = 0; k < 4; ++k)
                if (ptrs[k] && m.contains(ptrs[k], 4))
                    m.write<std::int32_t>(ptrs[k], static_cast<std::int32_t>(it == s.end() ? 1 : it->second.x[1 + k]));
            c.x[0] = it == s.end() ? 1 : it->second.x[1];
        } else if (name == "nvnTextureViewGetSwizzle") {
            const auto it = s.find(base);
            const GuestAddr ptrs[4] = {c.x[1], c.x[2], c.x[3], c.x[4]};
            for (int k = 0; k < 4; ++k)
                if (ptrs[k] && m.contains(ptrs[k], 4))
                    m.write<std::int32_t>(ptrs[k], static_cast<std::int32_t>(it == s.end() ? (2 + k) : it->second.x[k]));
        } else if (name == "nvnDepthStencilStateGetDepthWriteEnable") {
            const auto it = s.find(base);
            c.x[0] = it == s.end() ? 1 : it->second.x[0];
        } else if (name == "nvnDepthStencilStateGetDepthFunc") {
            const auto it = s.find(base);
            c.x[0] = it == s.end() ? 2 : it->second.x[0];
        } else {
            const auto it = s.find(base);
            c.x[0] = it == s.end() ? 0 : it->second.x[0];
        }
    }
}

// ---- programs --------------------------------------------------------------------------------------------
// One entry per live NVNprogram object (keyed by its guest address): Initialize on an address that is already
// live reuses the entry, Finalize drops it, so the counters are live programs/stages, not calls.
std::unordered_map<GuestAddr, std::vector<ProgramStage>> g_programs;
std::uint64_t g_program_gen = 1;

void program_initialize(GuestContext& c, GuestMemory&) {  // NVNboolean (NVNprogram*, NVNdevice*)
    auto& st = g_programs[c.x[0]];
    stats().stages -= st.size();
    st.clear();
    ++g_program_gen;
    stats().programs = g_programs.size();
    c.x[0] = 1;
}
void program_finalize(GuestContext& c, GuestMemory&) {
    if (const auto it = g_programs.find(c.x[0]); it != g_programs.end()) {
        stats().stages -= it->second.size();
        g_programs.erase(it);
        ++g_program_gen;
        stats().programs = g_programs.size();
    }
}
void program_set_shaders(GuestContext& c, GuestMemory& m) {  // NVNboolean (NVNprogram*, int count, const NVNshaderData*)
    const std::int32_t n = static_cast<std::int32_t>(c.x[1]);
    if (n < 0 || n > 6 || !m.contains(c.x[2], static_cast<std::uint64_t>(n) * 16))
        throw GuestStop{"nvnProgramSetShaders with a bad stage list", c.x[30]};
    auto& stages = g_programs[c.x[0]];
    stats().stages -= stages.size();
    stages.clear();
    for (std::int32_t i = 0; i < n; ++i)
        stages.push_back({m.read<std::uint64_t>(c.x[2] + i * 16), m.read<std::uint64_t>(c.x[2] + i * 16 + 8)});
    ++g_program_gen;
    stats().stages += stages.size();
    stats().programs = g_programs.size();
    c.x[0] = 1;
}

// ---- shader report: the programs really bound during the first kReportDraws submitted draws ---------------
constexpr std::uint64_t kReportDraws = 7500;
struct BoundProgram { std::vector<ProgramStage> stages; std::uint64_t binds = 0, draws = 0; };
std::map<GuestAddr, BoundProgram> g_bound;  // by program object; the stages seen at its first bind
GuestAddr g_current_program = 0;
std::uint64_t g_draws_seen = 0;
bool g_report_done = false;

// Instruction words of one stage: after the NVN header and the SPH, until EXIT followed by the end-of-program self branch, or a run
// of zero words. Scheduling words (every 4th) are skipped.
template <class F> std::uint64_t for_each_instruction(GuestMemory& m, GuestAddr code, F f, std::uint64_t* end_words = nullptr) {
    constexpr std::uint64_t kMaxWords = 0x4000;
    std::uint64_t count = 0, zeros = 0;
    bool exited = false;
    for (std::uint64_t i = 0; i < kMaxWords; ++i) {
        const GuestAddr a = code + shader::kNvnHeaderSize + shader::kSphSize + i * 8;
        if (!m.contains(a, 8)) break;
        const std::uint64_t w = m.read<std::uint64_t>(a);
        if (shader::is_sched_slot(i)) continue;
        if (exited && w == 0) break;
        zeros = w ? 0 : zeros + 1;
        if (zeros >= 3) break;
        const shader::OpInfo op = shader::classify(w);
        if (exited && op.name == "BRA") break;  // the trailing "BRA self" pad
        if (op.name == "EXIT") exited = true;
        f(w, op);
        ++count;
        if (end_words) *end_words = i + 1;
    }
    return count;
}

}  // namespace

void note_program_bind(GuestAddr program) {
    g_current_program = program;
    if (g_report_done) return;
    const auto it = g_programs.find(program);
    BoundProgram& b = g_bound[program];
    if (b.stages.empty() && it != g_programs.end()) b.stages = it->second;
    ++b.binds;
}
void note_draw(GuestMemory& m) {
    if (g_report_done) return;
    if (const auto it = g_bound.find(g_current_program); it != g_bound.end()) ++it->second.draws;
    if (++g_draws_seen >= kReportDraws) log_shader_report(m, "first draws");
}

void log_shader_report(GuestMemory& m, const char* why) {
    if (g_report_done) return;
    g_report_done = true;
    std::map<std::size_t, std::uint64_t> by_stage_count;
    std::map<std::string_view, std::uint64_t> ops;
    std::map<shader::Family, std::uint64_t> families;
    std::map<std::uint16_t, std::uint64_t> unknown_top;
    std::uint64_t instructions = 0, stages = 0, unknown = 0;
    const char* dump_dir = std::getenv("ARMSVR_NVN_DUMP_SHADERS");
    for (const auto& [addr, b] : g_bound) {
        ++by_stage_count[b.stages.size()];
        for (const ProgramStage& s : b.stages) {
            const auto code = gpu_to_guest(s.data_va);
            if (!code) continue;
            ++stages;
            std::uint64_t end = 0;
            instructions += for_each_instruction(m, *code, [&](std::uint64_t w, const shader::OpInfo& op) {
                ++ops[op.name], ++families[op.family];
                if (op.family == shader::Family::Unknown) ++unknown, ++unknown_top[static_cast<std::uint16_t>(w >> 52)];
            }, &end);
            if (dump_dir) {  // ARMSVR_NVN_DUMP_SHADERS=<dir>: raw stage code (header + SPH + stream), for the translator's development; game data: keep local
                static int serial = 0;
                char path[512];
                std::snprintf(path, sizeof path, "%s/shader_%02d.bin", dump_dir, serial++);
                if (FILE* out = std::fopen(path, "wb")) {
                    const std::uint64_t bytes = shader::kNvnHeaderSize + shader::kSphSize + (end + 3) / 4 * 4 * 8;
                    if (m.contains(*code, bytes)) std::fwrite(m.host(*code), 1, bytes, out);
                    std::fclose(out);
                }
            }
        }
    }
    log("shader report (%s, %llu draws): %zu distinct programs bound, %llu stages, %llu instructions (%llu not in the opcode table)",
        why, static_cast<unsigned long long>(g_draws_seen), g_bound.size(), static_cast<unsigned long long>(stages),
        static_cast<unsigned long long>(instructions), static_cast<unsigned long long>(unknown));
    std::string line;
    for (const auto& [n, k] : by_stage_count) line += " " + std::to_string(n) + " stages: " + std::to_string(k) + ";";
    log("  programs by stage count:%s", line.c_str());
    for (const auto& [addr, b] : g_bound) {
        log("  program 0x%llx: %zu stages, %llu binds, %llu draws", static_cast<unsigned long long>(addr), b.stages.size(),
            static_cast<unsigned long long>(b.binds), static_cast<unsigned long long>(b.draws));
        for (std::size_t i = 0; i < b.stages.size(); ++i) {  // the SPH (after the NVN header) tells the stage type and its I/O
            const auto code = gpu_to_guest(b.stages[i].data_va);
            if (!code || !m.contains(*code, 0x80)) continue;
            const GuestAddr sph = *code + shader::kNvnHeaderSize;
            const std::uint32_t w0 = m.read<std::uint32_t>(sph);
            std::string words;
            for (int k = 0; k < 20; ++k) {
                char buf[12];
                std::snprintf(buf, sizeof buf, " %08x", m.read<std::uint32_t>(sph + k * 4));
                words += buf;
            }
            log("    stage %zu at gpu 0x%llx: NVN magic %s, SPH type %u version %u, words%s", i,
                static_cast<unsigned long long>(b.stages[i].data_va), m.read<std::uint32_t>(*code) == shader::kNvnMagic ? "ok" : "MISSING",
                w0 & 0x1F, (w0 >> 5) & 0x1F, words.c_str());
        }
    }
    std::vector<std::pair<std::uint64_t, std::string_view>> top;
    for (const auto& [name, k] : ops) top.emplace_back(k, name);
    std::sort(top.rbegin(), top.rend());
    line.clear();
    for (std::size_t i = 0; i < top.size() && i < 40; ++i) line += " " + std::string(top[i].second) + "=" + std::to_string(top[i].first);
    log("  most frequent instructions:%s", line.c_str());
    line.clear();
    for (const auto& [f, k] : families) line += " " + std::string(shader::family_name(f)) + "=" + std::to_string(k);
    log("  by family:%s", line.c_str());
    line.clear();
    for (const auto& [t, k] : unknown_top) {
        char buf[32];
        std::snprintf(buf, sizeof buf, " %03x=%llu", t, static_cast<unsigned long long>(k));
        line += buf;
    }
    if (!line.empty()) log("  unclassified, by top 12 bits:%s", line.c_str());
}

namespace {

// ---- device / queue / event odds and ends -----------------------------------------------------------------
void nop(GuestContext&, GuestMemory&) {}
void zero(GuestContext& c, GuestMemory&) { c.x[0] = 0; }
// Handles: NVNtextureHandle = texture id | sampler id << 20 (the values the game puts in its descriptor pools' slots).
void texture_handle(GuestContext& c, GuestMemory&) { c.x[0] = (c.x[2] << 20) | (c.x[1] & 0xFFFFF); }  // (device, textureId, samplerId)
void id_handle(GuestContext& c, GuestMemory&) { c.x[0] = c.x[1] & 0xFFFFF; }                         // texel fetch / image / separate texture
void separate_sampler_handle(GuestContext& c, GuestMemory&) { c.x[0] = c.x[1] << 20; }

std::unordered_map<GuestAddr, std::uint32_t> g_event_values;
void event_initialize(GuestContext& c, GuestMemory&) { g_event_values[c.x[0]] = 0, c.x[0] = 1; }  // NVNboolean (event, builder)
void event_finalize(GuestContext& c, GuestMemory&) { g_event_values.erase(c.x[0]); }
void event_signal(GuestContext& c, GuestMemory&) { g_event_values[c.x[0]] = static_cast<std::uint32_t>(c.x[2]); }  // (event, mode, value)
void event_get_value(GuestContext& c, GuestMemory&) { c.x[0] = g_event_values[c.x[0]]; }

}  // namespace

const std::vector<ProgramStage>* program_stages_ptr(GuestAddr program) {
    const auto it = g_programs.find(program);
    return it == g_programs.end() ? nullptr : &it->second;
}

std::uint64_t program_generation() { return g_program_gen; }

std::shared_ptr<const StateSnapshot> snapshot_state(GuestAddr obj) {
    const auto it = g_states.find(obj);
    return it == g_states.end() ? nullptr : it->second.snap();
}

ParsedVertexAttrib snapshot_vertex_attrib(GuestAddr obj) {
    const auto it = g_states.find(obj);
    return it == g_states.end() ? ParsedVertexAttrib{} : it->second.snap()->vattrib;
}

ParsedVertexStream snapshot_vertex_stream(GuestAddr obj) {
    const auto it = g_states.find(obj);
    return it == g_states.end() ? ParsedVertexStream{} : it->second.snap()->vstream;
}

TextureViewData snapshot_texture_view(GuestMemory& m, GuestAddr obj) {
    TextureViewData tv{};
    if (!obj) return tv;
    PackedTextureView pv;
    if (read_tex_view(m, obj, pv)) {
        tv.mask = static_cast<std::uint8_t>(pv.mask);
        if (tv.mask == 0) return tv;
        for (int k = 0; k < 4; ++k) tv.swizzle[k] = pv.swizzle[k];
        tv.base_level = pv.base_level;
        tv.num_levels = pv.num_levels;
        tv.min_layer = pv.min_layer;
        tv.num_layers = pv.num_layers;
        tv.format = pv.format;
        tv.ds_mode = pv.ds_mode;
        tv.target = pv.target;
        return tv;
    }
    const auto it = g_states.find(obj);
    if (it == g_states.end()) return tv;
    const StateMap& sm = it->second.map;
    if (const auto e = sm.find("nvnTextureViewSetLevels"); e != sm.end()) {
        tv.mask |= 1u << 0;
        tv.base_level = static_cast<std::uint32_t>(e->second.x[0]);
        tv.num_levels = static_cast<std::uint32_t>(e->second.x[1]);
    }
    if (const auto e = sm.find("nvnTextureViewSetLayers"); e != sm.end()) {
        tv.mask |= 1u << 1;
        tv.min_layer = static_cast<std::uint32_t>(e->second.x[0]);
        tv.num_layers = static_cast<std::uint32_t>(e->second.x[1]);
    }
    if (const auto e = sm.find("nvnTextureViewSetFormat"); e != sm.end()) {
        tv.mask |= 1u << 2;
        tv.format = static_cast<std::uint32_t>(e->second.x[0]);
    }
    if (const auto e = sm.find("nvnTextureViewSetSwizzle"); e != sm.end()) {
        tv.mask |= 1u << 3;
        for (int k = 0; k < 4; ++k) tv.swizzle[k] = static_cast<std::uint8_t>(e->second.x[k] & 7u);
    }
    if (const auto e = sm.find("nvnTextureViewSetDepthStencilMode"); e != sm.end()) {
        tv.mask |= 1u << 4;
        tv.ds_mode = static_cast<std::uint32_t>(e->second.x[0]);
    }
    if (const auto e = sm.find("nvnTextureViewSetTarget"); e != sm.end()) {
        tv.mask |= 1u << 5;
        tv.target = static_cast<std::uint32_t>(e->second.x[0]);
    }
    return tv;
}

}  // namespace nvn

void register_nvn_state(HleTable& t) {
    using namespace nvn;
    for (const auto& p : nvn_procs()) {
        const std::string n = p.name;
        if (n.rfind("nvnTextureView", 0) == 0) {
            t.add_named(n, texture_view_call);
            continue;
        }
        for (const char* f : kFamilies)
            if (n.compare(3, std::strlen(f), f) == 0 && n.rfind("nvn", 0) == 0) t.add_named(n, state_call);
    }
    t.add("nvnProgramInitialize", program_initialize);
    t.add("nvnProgramFinalize", program_finalize);
    t.add("nvnProgramSetShaders", program_set_shaders);
    {
        std::mutex* saved_ser = t.serialize;
        t.serialize = nullptr;
        t.add("nvnProgramSetDebugLabel", nop);
        t.add("nvnProgramSetSubroutineLinkage", nop);

        t.add("nvnDeviceFinalize", nop);
        t.add("nvnDeviceGetTextureHandle", texture_handle);
        for (const char* n : {"nvnDeviceGetTexelFetchHandle", "nvnDeviceGetImageHandle", "nvnDeviceGetSeparateTextureHandle"})
            t.add(n, id_handle);
        t.add("nvnDeviceGetSeparateSamplerHandle", separate_sampler_handle);
        for (const char* n : {"nvnDeviceGenerateDebugDomainId", "nvnDeviceIsExternalDebuggerAttached", "nvnQueueGetError",
                              "nvnQueueGetTotalCommandMemoryUsed", "nvnQueueGetTotalControlMemoryUsed", "nvnQueueGetTotalComputeMemoryUsed"})
            t.add(n, zero);
        for (const char* n : {"nvnDeviceRegisterFastClearColor", "nvnDeviceRegisterFastClearColori", "nvnDeviceRegisterFastClearColorui",
                              "nvnDeviceRegisterFastClearDepth", "nvnDeviceApplyDeferredFinalizes", "nvnDeviceWalkDebugDatabase",
                              "nvnQueueResetMemoryUsageCounts", "nvnQueueSetDebugLabel", "nvnBufferSetDebugLabel", "nvnBufferFlushMappedRange",
                              "nvnBufferInvalidateMappedRange", "nvnEventBuilderSetDefaults", "nvnEventBuilderSetStorage"})
            t.add(n, nop);
        t.add("nvnBufferGetDebugID", zero);
        t.serialize = saved_ser;
    }
    t.add("nvnEventInitialize", event_initialize);
    t.add("nvnEventFinalize", event_finalize);
    t.add("nvnEventSignal", event_signal);
    t.add("nvnEventGetValue", event_get_value);
}

}  // namespace armsvr

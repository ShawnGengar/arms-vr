#pragma once
// Shared by the nvn shim's translation units (nvn_core.cpp, nvn_state.cpp). Not for the rest of the runtime.
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/guest.h"

namespace armsvr::nvn {

// Global NVN serialization mutex shared by all nvn* HLE calls (unlocked only while the present pacer sleeps).
std::mutex& nvn_mutex();

// Fixed-size NVN state objects (blend, depth/stencil, polygon, vertex attrib/stream, texture view...) live in
// guest memory owned by the game; the shim keeps their contents on the host, keyed by address, as the raw
// arguments of each setter (by proc name), plus pre-parsed compact snapshots cached until mutated.
struct StateArgs {
    std::uint64_t x[5]{}, v[2]{};  // integer args after the object, low 64 bits of V0/V1 (float args)
    bool operator==(const StateArgs&) const = default;
};
using StateMap = std::map<std::string, StateArgs, std::less<>>;

struct ParsedBlend {
    std::uint8_t target = 0, src_c = 2, dst_c = 1, op_c = 1, src_a = 2, dst_a = 1, op_a = 1;
};
struct ParsedColor {
    std::uint8_t blend_enable_mask = 0;
};
struct ParsedChannelMask {
    std::uint8_t write_mask[8] = {0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF, 0xF};
};
struct ParsedDepthStencil {
    std::uint8_t depth_test = 0, depth_write = 1, depth_func = 2, stencil_test = 0;
    std::uint8_t front_fail = 1, front_dfail = 1, front_pass = 1, front_func = 8;
    std::uint8_t back_fail = 1, back_dfail = 1, back_pass = 1, back_func = 8;
};
struct ParsedPolygon {
    std::uint8_t cull_face = 0, front_face = 1, poly_offset_enables = 0;
};
struct ParsedVertexAttrib {
    std::uint32_t format = 0, offset = 0, stream = 0;
};
struct ParsedVertexStream {
    std::uint32_t stride = 0, divisor = 0;
};
struct StateSnapshot {
    ParsedBlend blend;
    ParsedColor color;
    ParsedChannelMask channel_mask;
    ParsedDepthStencil depth_stencil;
    ParsedPolygon polygon;
    ParsedVertexAttrib vattrib;
    ParsedVertexStream vstream;
};
struct TextureViewData {
    std::uint8_t mask = 0;  // bit 0: levels, 1: layers, 2: format, 3: swizzle, 4: ds_mode, 5: target
    std::uint8_t swizzle[4] = {2, 3, 4, 5};
    std::uint32_t base_level = 0, num_levels = 0;
    std::uint32_t min_layer = 0, num_layers = 0;
    std::uint32_t format = 0, ds_mode = 0, target = 0;
    bool valid() const { return mask != 0; }
};

std::shared_ptr<const StateSnapshot> snapshot_state(GuestAddr obj);  // nullptr if unknown
ParsedVertexAttrib snapshot_vertex_attrib(GuestAddr obj);
ParsedVertexStream snapshot_vertex_stream(GuestAddr obj);
TextureViewData snapshot_texture_view(GuestMemory& m, GuestAddr obj);

// Stages bound by nvnProgramSetShaders: GPU address of the code (NVN header + SPH + instructions) and control section.
struct ProgramStage { std::uint64_t data_va = 0, control = 0; };
const std::vector<ProgramStage>* program_stages_ptr(GuestAddr program);  // nullptr if unknown
std::uint64_t program_generation();  // bumped on any Initialize / Finalize / SetShaders

// GPU virtual address (NVNbufferAddress) -> the guest address of that memory (the pool's storage + offset).
std::optional<GuestAddr> gpu_to_guest(std::uint64_t va);  // defined in nvn_core.cpp

struct Stats {
    std::atomic<std::uint64_t> programs{0}, stages{0};
    std::atomic<std::uint64_t> recorded_commands{0}, recorded_draws{0}, recorded_dispatches{0}, lists{0};
    std::atomic<std::uint64_t> submits{0}, submitted_commands{0}, submitted_draws{0}, submitted_dispatches{0};
    std::atomic<std::uint64_t> texture_uploads{0}, presents{0}, map_calls{0};
};
Stats& stats();
void log_stats(const char* why);  // one line with the counters above

// Shader report (nvn_state.cpp), fed by the command executor as it replays submitted lists.
void note_program_bind(GuestAddr program);
void note_draw(GuestMemory& m);                            // prints the report once, at the 7500th draw
void log_shader_report(GuestMemory& m, const char* why);   // also callable at exit (no-op once printed)

}  // namespace armsvr::nvn

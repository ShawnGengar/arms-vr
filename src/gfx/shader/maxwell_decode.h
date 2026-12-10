#pragma once
// Maxwell (SM 5.x, Tegra X1) shader binary: first stage of the Maxwell -> SPIR-V translator (see DESIGN.md).
// Instructions are 64-bit; every group of 4 words starts with a scheduling word (stall counts, barriers), so
// words 0, 4, 8... of the instruction stream are not instructions. Graphics shaders start with a 0x50-byte
// shader program header (SPH) before the stream.
// The opcode table matches the top 16 bits against patterns (as in public Maxwell decoders such as envydis /
// yuzu); it covers the common ALU, memory, texture and control-flow families and is best effort:
// unmatched words are reported as "?" with their top 12 bits, so the table grows from real shaders.
#include <cstdint>
#include <string_view>

namespace armsvr::shader {

enum class Family : std::uint8_t { Unknown, Float, Integer, Conversion, Move, Predicate, Memory, Texture, Attribute, Control, Misc };

struct OpInfo {
    std::string_view name;  // mnemonic with its operand form (e.g. FFMA_RR, FADD_IMM); "?" if unknown
    Family family = Family::Unknown;
};

OpInfo classify(std::uint64_t word);
constexpr bool is_sched_slot(std::uint64_t index_in_stream) { return index_in_stream % 4 == 0; }
std::string_view family_name(Family f);

// NVN stage code (NVNshaderData.data) = 0x30-byte NVN header (magic 0x12345678 at +0) + 0x50-byte SPH + stream,
// as seen in ARMS' programs (SPH word 0: bits 0-4 type, 1 = vertex, 2 = pixel; bits 5-9 version, = 3).
constexpr std::uint32_t kNvnHeaderSize = 0x30, kNvnMagic = 0x12345678;
constexpr std::uint32_t kSphSize = 0x50;  // bytes before the instruction stream of a graphics stage

}  // namespace armsvr::shader

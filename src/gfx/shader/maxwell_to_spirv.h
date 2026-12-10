#pragma once
// Maxwell (SM 5.x) -> SPIR-V translator, MVP (see DESIGN.md).
// Control flow is translated with a dispatcher: one loop whose body switches on a "pc" variable holding the current
// basic block; SSY/SYNC and PBK/BRK use small explicit stacks. Always structured, whatever the CFG looks like.
// Registers R0..R254 and predicates P0..P6 become Function variables (uint / bool); float ops bitcast at the edges.
#include <cstdint>
#include <string>
#include <vector>

namespace armsvr::shader {

enum class Stage { Vertex, Fragment };

// Resource layout shared with the executor: descriptor set 0.
constexpr std::uint32_t kUboBindingBase[2] = {0, 18};   // c[bank] of the vertex / fragment stage -> binding base + bank
constexpr std::uint32_t kTexBindingBase[2] = {40, 72};  // combined image sampler for stage & texture slot s -> base + s
constexpr std::uint32_t kMaxTexSlots = 32;
constexpr std::uint32_t kNumBanks = 18;

enum class TexDim : std::uint8_t { None = 0, Tex1D, Tex1DArray, Tex2D, Tex2DArray, Tex3D, Cube, CubeArray };

struct ShaderIO {
    std::uint32_t ubo_mask = 0;          // constant buffer banks read
    std::uint32_t inputs = 0;            // generic attribute locations read (VS: vertex attribs, PS: varyings)
    std::uint32_t outputs = 0;           // generic varyings written (VS)
    std::uint32_t flat_inputs = 0;       // PS inputs read with IPA.CONSTANT / SC
    std::uint32_t tex_slots = 0;         // texture slots sampled
    TexDim tex_dim[kMaxTexSlots] = {};   // sampled dimensionality per slot
    std::uint32_t color_outputs = 0;     // PS: render targets written (from the SPH)
    bool reads_frag_coord = false;       // PS: reads BuiltIn FragCoord (x/y)
    std::uint32_t instructions = 0, unsupported = 0;
    std::vector<std::string> notes;      // first occurrences of unsupported forms
};

struct TranslateOptions {
    Stage stage = Stage::Vertex;
    std::uint32_t int_inputs = 0;      // VS: attribute locations with an unsigned integer format (declared uvec4)
    std::uint32_t sint_inputs = 0;     // VS: attribute locations with a signed integer format (declared ivec4)
    std::uint32_t uscaled_inputs = 0;  // VS: UI2F attribute locations bound as UINT and converted via OpConvertUToF
    std::uint32_t sscaled_inputs = 0;  // VS: I2F attribute locations bound as SINT and converted via OpConvertSToF
    std::uint32_t force_outputs = 0;   // VS: extra varyings to declare and zero-initialise (read by the paired PS)
    bool depth_minus_w = true;         // VS: NVN depth mode NEAR_IS_MINUS_W (GL clip z) -> remap to Vulkan's 0..w
    bool write_point_size = false;     // VS: emit BuiltIn PointSize = 1.0 when drawn with POINT_LIST topology
    float frag_coord_inv_scale = 1.0f; // PS: reciprocal internal resolution scale applied to FragCoord.xy
};

// `code` points at the stage data: 0x30-byte NVN header, 0x50-byte SPH, then the instruction stream.
// Returns false (with io.notes explaining) if the stage cannot be translated at all.
bool translate(const std::uint8_t* code, std::size_t size, const TranslateOptions& opt, std::vector<std::uint32_t>& spirv,
               ShaderIO& io);

// Pass 1 only (no SPIR-V): which varyings a VS writes / a PS reads, used to pair stages.
ShaderIO scan(const std::uint8_t* code, std::size_t size, Stage stage);

}  // namespace armsvr::shader

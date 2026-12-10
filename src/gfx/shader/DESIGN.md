# Maxwell → SPIR-V translator (design)

Goal: turn each NVN program stage the game binds into a SPIR-V module that a Vulkan pipeline can use, on demand,
with a cache. Only `maxwell_decode.{h,cpp}` (instruction classes, used by the shader report) exists today.

## Input, as observed in ARMS

- `nvnProgramSetShaders` gives, per stage, `NVNshaderData{ data (GPU address), control (CPU pointer) }`.
- At `data`: a **0x30-byte NVN header** (magic `0x12345678`), then the **0x50-byte SPH** (shader program header),
  then the instruction stream. SPH word 0: bits 0–4 type (1 vertex, 2 pixel), bits 5–9 version (3).
- The stream: 64-bit words in groups of 4, word 0 of each group = scheduling (ignored by the translator).
- `control`: magic `0x98761234`, not decoded yet. It is the NVN compiler's metadata (expected: constant-buffer and
  texture binding tables, work-group size for compute). Decode it before resource mapping (stage 5).
- Shader report (`nvn_state.cpp`, printed after 7500 draws): which programs are bound, how often, instruction mix.

## Pipeline

```
NVN stage code ──► 1 decode ──► 2 CFG ──► 3 IR (SSA) ──► 4 structurize ──► 5 resources ──► 6 SPIR-V ──► VkShaderModule
   (+ control)      opcodes,      basic     regs/preds/     SSY/PBK/SYNC/      cbufs, attrs,     emitter      (cache by hash)
                    operands      blocks    CC as values    BRK → if/loop      textures
```

1. **Decode** (`maxwell_decode`): extend `classify` into a full decoder: opcode + operand fields (Rd, Ra, Rb,
   immediate / constant `c[bank][offset]`, predicate guard, `.CC`, saturate, negate/abs, rounding, type).
   One table, keyed like today by the top bits; each entry gets a field extractor.
2. **CFG**: split at branch targets and after `BRA/EXIT/KIL/SYNC/BRK`; resolve `SSY`/`PBK` targets into a
   reconvergence stack (Maxwell's divergence model) so `SYNC`/`BRK` become ordinary edges.
3. **IR**: registers R0–R254 (RZ = 0), predicates P0–P6 (PT = true), the CC flag, attribute and output slots, as
   typed SSA values (f32/i32/u32/bool). Untyped register moves get their type from use (Maxwell registers are
   32-bit untyped; the IR bitcasts at the edges, like SPIR-V `OpBitcast`).
4. **Structurize**: SPIR-V needs structured control flow (`OpSelectionMerge`/`OpLoopMerge`). Most game shaders
   are straight-line or nested if/else from SSY/SYNC; loops from PBK/BRK. Fall back to a dispatcher loop
   (state variable + switch) for irreducible pieces.
5. **Resources**:
   - Constant buffers `c[b][o]`: one uniform buffer per bank, bound from `nvnCommandBufferBindUniformBuffer`
     (GPU address + size → pool `VkBuffer` + offset); `LDC` with indexing → `OpAccessChain` on a uint array.
   - Attributes: `ALD`/`AST`/`IPA` addresses → SPIR-V `Location`s from the SPH input/output masks (generic
     attribute n at 0x80 + 16·n; position, point size, clip distances at their fixed addresses).
   - Textures: `TEX/TEXS/TLD/TLD4` take a texture slot (bound handle) → combined image sampler in a descriptor
     array indexed by slot; the handle's sampler part chooses the `VkSampler`.
   - Pixel outputs: SPH render-target mask → `Location` per colour target; depth via `FragDepth`.
6. **SPIR-V**: a small hand-written emitter (word stream + id allocator, ~1 kLOC) rather than a dependency;
   SPIRV-Headers only for the enums. Validation in debug runs with `spirv-val` when the Vulkan SDK is installed.

## Pipelines and state

- Key: (vertex stage hash, pixel stage hash, vertex attrib/stream state, blend/depth/raster/channel-mask state,
  render-target formats). Dynamic rendering (Vulkan 1.3), dynamic viewport/scissor, so the key stays small.
- The command executor (`nvn_core.cpp`, `execute`) already tracks render targets, viewport, scissor, the texture
  pool and bound textures; draws will look up the pipeline and record `vkCmdDraw*` inside a dynamic-rendering scope.

## Order of work (driven by the report)

1. The composite program bound for the first 7500 draws (vertex + pixel, a few dozen instructions): enough of
   `ALD/AST/IPA`, `FFMA/FMUL/FADD`, `MOV32I`, `TEXS`, `EXIT` to draw a textured full-screen triangle.
2. Grow the decoder from the "unclassified" line of the report and from the next scenes' programs.
3. Control flow (SSY/PBK) and structurization when the first branching shader shows up.
4. Compute (`Dispatch`) when the game submits it (none so far).

## Testing

- Unit tests on hand-assembled instruction words (decoder fields, CFG on small programs) in `gfx_test`.
- Golden SPIR-V per translated program (disassembly text) kept **locally** only: shaders are game data
  (see CLAUDE.md, no distribution of game assets or derived code).

#pragma once
// Minimal SPIR-V 1.0 module writer: ids, types/constants (deduplicated), decorations and a linear function body.
// Enough for the Maxwell translator; no external dependency (opcode numbers from the public SPIR-V spec).
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace armsvr::shader::spv {

using Id = std::uint32_t;

enum Op : std::uint16_t {
    OpExtInstImport = 11, OpExtInst = 12, OpMemoryModel = 14, OpEntryPoint = 15, OpExecutionMode = 16, OpCapability = 17,
    OpExtension = 10,
    OpTypeVoid = 19, OpTypeBool = 20, OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypeImage = 25,
    OpTypeSampledImage = 27, OpTypeArray = 28, OpTypeStruct = 30, OpTypePointer = 32, OpTypeFunction = 33,
    OpConstantTrue = 41, OpConstantFalse = 42, OpConstant = 43, OpConstantComposite = 44,
    OpFunction = 54, OpFunctionEnd = 56, OpVariable = 59, OpLoad = 61, OpStore = 62, OpAccessChain = 65,
    OpDecorate = 71, OpMemberDecorate = 72,
    OpVectorExtractDynamic = 77, OpCompositeConstruct = 80, OpCompositeExtract = 81,
    OpSampledImage = 86, OpImageSampleImplicitLod = 87, OpImageSampleExplicitLod = 88,
    OpImageFetch = 95, OpImageGather = 96, OpImage = 100, OpImageQuerySizeLod = 103, OpImageQueryLod = 105, OpImageQueryLevels = 106,
    OpConvertFToU = 109, OpConvertFToS = 110, OpConvertSToF = 111, OpConvertUToF = 112, OpBitcast = 124,
    OpSNegate = 126, OpFNegate = 127, OpIAdd = 128, OpFAdd = 129, OpISub = 130, OpIMul = 132, OpFMul = 133,
    OpFDiv = 136, OpSelect = 169, OpIEqual = 170, OpINotEqual = 171, OpUGreaterThan = 172, OpSGreaterThan = 173,
    OpUGreaterThanEqual = 174, OpSGreaterThanEqual = 175, OpULessThan = 176, OpSLessThan = 177,
    OpULessThanEqual = 178, OpSLessThanEqual = 179, OpFOrdEqual = 180, OpFUnordEqual = 181, OpFOrdNotEqual = 182,
    OpFUnordNotEqual = 183, OpFOrdLessThan = 184, OpFUnordLessThan = 185, OpFOrdGreaterThan = 186,
    OpFUnordGreaterThan = 187, OpFOrdLessThanEqual = 188, OpFUnordLessThanEqual = 189,
    OpFOrdGreaterThanEqual = 190, OpFUnordGreaterThanEqual = 191, OpIsNan = 156, OpIsInf = 157,
    OpLogicalOr = 166, OpLogicalAnd = 167, OpLogicalNot = 168, OpLogicalNotEqual = 165, OpLogicalEqual = 164,
    OpShiftRightLogical = 194, OpShiftRightArithmetic = 195, OpShiftLeftLogical = 196,
    OpBitwiseOr = 197, OpBitwiseXor = 198, OpBitwiseAnd = 199, OpNot = 200,
    OpBitFieldSExtract = 202, OpBitFieldUExtract = 203,
    OpLoopMerge = 246, OpSelectionMerge = 247, OpLabel = 248, OpBranch = 249, OpBranchConditional = 250,
    OpSwitch = 251, OpKill = 252, OpReturn = 253,
};

// GLSL.std.450 extended instructions used.
enum Glsl : std::uint32_t { SAbs = 5, FAbs = 4, Floor = 8, Ceil = 9, Fract = 10, Sin = 13, Cos = 14, Exp2 = 29, Log2 = 30,
                            Sqrt = 31, InverseSqrt = 32, FMin = 37, UMin = 38, SMin = 39, FMax = 40, UMax = 41, SMax = 42,
                            FClamp = 43, SClamp = 45, Fma = 50, NMin = 79, NMax = 80, NClamp = 81, Trunc = 3, RoundEven = 2 };

class Module {
public:
    Id id() { return next_++; }

    // Types (deduplicated)
    Id t_void(), t_bool(), t_u32(), t_s32(), t_f32(), t_vec(Id comp, std::uint32_t n), t_ptr(std::uint32_t sc, Id t);
    Id t_array(Id elem, std::uint32_t len), t_struct(const std::vector<Id>& members), t_func(Id ret);
    Id t_image(std::uint32_t dim, bool arrayed), t_image2d(bool array), t_sampled(Id image);
    // Constants
    Id c_u32(std::uint32_t v), c_f32(float v), c_bool(bool v);

    // Raw sections
    void capability(std::uint32_t c);
    void extension(const std::string& name);
    void set_addressing_model(std::uint32_t model) { addr_model_ = model; }
    Id glsl();
    void decorate(Id target, std::uint32_t dec, std::initializer_list<std::uint32_t> args = {});
    void member_decorate(Id t, std::uint32_t m, std::uint32_t dec, std::initializer_list<std::uint32_t> args = {});
    Id global(Id ptr_type, std::uint32_t storage);  // OpVariable at module scope
    void entry(std::uint32_t model, Id fn, const std::string& name, const std::vector<Id>& interface);
    void exec_mode(Id fn, std::uint32_t mode) { emit(modes_, OpExecutionMode, {fn, mode}); }

    // Function body: instructions with a result (returns it) or without.
    Id op(Op o, Id type, std::initializer_list<std::uint32_t> operands);
    Id op(Op o, Id type, const std::vector<std::uint32_t>& operands);
    void op0(Op o, std::initializer_list<std::uint32_t> operands);
    void op0(Op o, const std::vector<std::uint32_t>& operands);
    Id ext(Id type, std::uint32_t inst, std::initializer_list<Id> args);
    void label(Id l) { op0(OpLabel, {l}); }
    Id local(Id ptr_type);  // OpVariable Function (hoisted to the entry block)

    std::vector<std::uint32_t> finish(Id main_fn);  // assembles header + all sections; main_fn body must be complete

private:
    static void emit(std::vector<std::uint32_t>& to, Op o, std::initializer_list<std::uint32_t> ops);
    static void emit(std::vector<std::uint32_t>& to, Op o, const std::vector<std::uint32_t>& ops);
    Id type(const std::vector<std::uint32_t>& key, Op o, std::vector<std::uint32_t> ops);

    Id next_ = 1, glsl_ = 0;
    std::uint32_t addr_model_ = 0;  // 0 = Logical, 5348 = PhysicalStorageBuffer64
    std::vector<std::uint32_t> caps_, caps_seen_, exts_, ext_, entries_, modes_, decos_, globals_, locals_, body_;
    std::map<std::vector<std::uint32_t>, Id> types_;
};

}  // namespace armsvr::shader::spv

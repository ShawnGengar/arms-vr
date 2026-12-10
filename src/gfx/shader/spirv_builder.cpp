#include "gfx/shader/spirv_builder.h"

#include <algorithm>
#include <cstring>

namespace armsvr::shader::spv {

void Module::emit(std::vector<std::uint32_t>& to, Op o, std::initializer_list<std::uint32_t> ops) {
    to.push_back(static_cast<std::uint32_t>(ops.size() + 1) << 16 | o);
    to.insert(to.end(), ops.begin(), ops.end());
}
void Module::emit(std::vector<std::uint32_t>& to, Op o, const std::vector<std::uint32_t>& ops) {
    to.push_back(static_cast<std::uint32_t>(ops.size() + 1) << 16 | o);
    to.insert(to.end(), ops.begin(), ops.end());
}

Id Module::type(const std::vector<std::uint32_t>& key, Op o, std::vector<std::uint32_t> ops) {
    if (const auto it = types_.find(key); it != types_.end()) return it->second;
    const Id r = id();
    // Types put the result id first; constants have (result type, result id, value...).
    const bool constant = o == OpConstant || o == OpConstantTrue || o == OpConstantFalse || o == OpConstantComposite;
    ops.insert(constant ? ops.begin() + 1 : ops.begin(), r);
    emit(globals_, o, ops);
    return types_[key] = r;
}

Id Module::t_void() { return type({OpTypeVoid}, OpTypeVoid, {}); }
Id Module::t_bool() { return type({OpTypeBool}, OpTypeBool, {}); }
Id Module::t_u32() { return type({OpTypeInt, 32, 0}, OpTypeInt, {32, 0}); }
Id Module::t_s32() { return type({OpTypeInt, 32, 1}, OpTypeInt, {32, 1}); }
Id Module::t_f32() { return type({OpTypeFloat, 32}, OpTypeFloat, {32}); }
Id Module::t_vec(Id c, std::uint32_t n) { return type({OpTypeVector, c, n}, OpTypeVector, {c, n}); }
Id Module::t_ptr(std::uint32_t sc, Id t) { return type({OpTypePointer, sc, t}, OpTypePointer, {sc, t}); }
Id Module::t_func(Id ret) { return type({OpTypeFunction, ret}, OpTypeFunction, {ret}); }
Id Module::t_array(Id e, std::uint32_t len) {
    const Id l = c_u32(len);
    return type({OpTypeArray, e, l}, OpTypeArray, {e, l});
}
Id Module::t_struct(const std::vector<Id>& m) {  // not deduplicated: blocks carry their own decorations
    const Id r = id();
    std::vector<std::uint32_t> ops{r};
    ops.insert(ops.end(), m.begin(), m.end());
    emit(globals_, OpTypeStruct, ops);
    return r;
}
Id Module::t_image(std::uint32_t dim, bool arrayed) {
    const Id f = t_f32();
    const std::uint32_t arr = arrayed ? 1u : 0u;
    return type({OpTypeImage, f, dim, 0, arr}, OpTypeImage, {f, dim, 0, arr, 0, 1, 0});
}
Id Module::t_image2d(bool array) { return t_image(1, array); }
Id Module::t_sampled(Id image) { return type({OpTypeSampledImage, image}, OpTypeSampledImage, {image}); }

Id Module::c_u32(std::uint32_t v) { return type({OpConstant, t_u32(), v}, OpConstant, {t_u32(), v}); }
Id Module::c_f32(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    return type({OpConstant, t_f32(), b}, OpConstant, {t_f32(), b});
}
Id Module::c_bool(bool v) {
    const Op o = v ? OpConstantTrue : OpConstantFalse;
    return type({o, t_bool()}, o, {t_bool()});
}

void Module::capability(std::uint32_t c) {
    if (std::find(caps_seen_.begin(), caps_seen_.end(), c) != caps_seen_.end()) return;
    caps_seen_.push_back(c);
    emit(caps_, OpCapability, {c});
}
void Module::extension(const std::string& name) {
    std::vector<std::uint32_t> ops((name.size() + 4) / 4, 0);
    std::memcpy(ops.data(), name.data(), name.size());
    emit(exts_, OpExtension, ops);
}

Id Module::glsl() {
    if (!glsl_) {
        glsl_ = id();
        const char name[] = "GLSL.std.450";  // 12 chars + NUL, padded to 4 words
        std::uint32_t w[4] = {};
        std::memcpy(w, name, sizeof name);
        emit(ext_, OpExtInstImport, {glsl_, w[0], w[1], w[2], w[3]});
    }
    return glsl_;
}

void Module::decorate(Id t, std::uint32_t dec, std::initializer_list<std::uint32_t> args) {
    std::vector<std::uint32_t> ops{t, dec};
    ops.insert(ops.end(), args.begin(), args.end());
    emit(decos_, OpDecorate, ops);
}
void Module::member_decorate(Id t, std::uint32_t m, std::uint32_t dec, std::initializer_list<std::uint32_t> args) {
    std::vector<std::uint32_t> ops{t, m, dec};
    ops.insert(ops.end(), args.begin(), args.end());
    emit(decos_, OpMemberDecorate, ops);
}
Id Module::global(Id ptr_type, std::uint32_t storage) {
    const Id r = id();
    emit(globals_, OpVariable, {ptr_type, r, storage});
    return r;
}
void Module::entry(std::uint32_t model, Id fn, const std::string& name, const std::vector<Id>& interface) {
    std::vector<std::uint32_t> ops{model, fn};
    std::vector<std::uint32_t> str((name.size() + 4) / 4, 0);
    std::memcpy(str.data(), name.data(), name.size());
    ops.insert(ops.end(), str.begin(), str.end());
    ops.insert(ops.end(), interface.begin(), interface.end());
    emit(entries_, OpEntryPoint, ops);
}

Id Module::op(Op o, Id type, std::initializer_list<std::uint32_t> operands) {
    const Id r = id();
    std::vector<std::uint32_t> ops{type, r};
    ops.insert(ops.end(), operands.begin(), operands.end());
    emit(body_, o, ops);
    return r;
}
Id Module::op(Op o, Id type, const std::vector<std::uint32_t>& operands) {
    const Id r = id();
    std::vector<std::uint32_t> ops{type, r};
    ops.insert(ops.end(), operands.begin(), operands.end());
    emit(body_, o, ops);
    return r;
}
void Module::op0(Op o, std::initializer_list<std::uint32_t> operands) { emit(body_, o, operands); }
void Module::op0(Op o, const std::vector<std::uint32_t>& operands) { emit(body_, o, operands); }
Id Module::ext(Id type, std::uint32_t inst, std::initializer_list<Id> args) {
    std::vector<std::uint32_t> ops{glsl(), inst};
    ops.insert(ops.end(), args.begin(), args.end());
    return op(OpExtInst, type, ops);
}
Id Module::local(Id ptr_type) {
    const Id r = id();
    emit(locals_, OpVariable, {ptr_type, r, 7 /* Function */});
    return r;
}

std::vector<std::uint32_t> Module::finish(Id main_fn) {
    // Function header: OpFunction void main ; first label ; hoisted locals ; body ; OpFunctionEnd.
    // body_ must start with the entry OpLabel; locals are inserted right after it.
    std::vector<std::uint32_t> fn;
    const Id vt = t_void(), ft = t_func(vt);
    emit(fn, OpFunction, {vt, main_fn, 0, ft});
    std::size_t first_label_len = body_.empty() ? 0 : (body_[0] >> 16);
    fn.insert(fn.end(), body_.begin(), body_.begin() + first_label_len);
    fn.insert(fn.end(), locals_.begin(), locals_.end());
    fn.insert(fn.end(), body_.begin() + first_label_len, body_.end());
    emit(fn, OpFunctionEnd, {});

    std::vector<std::uint32_t> out{0x07230203, 0x00010000, 0, next_, 0};
    out.insert(out.end(), caps_.begin(), caps_.end());
    out.insert(out.end(), exts_.begin(), exts_.end());
    out.insert(out.end(), ext_.begin(), ext_.end());
    emit(out, OpMemoryModel, {addr_model_, 1 /* GLSL450 */});
    out.insert(out.end(), entries_.begin(), entries_.end());
    out.insert(out.end(), modes_.begin(), modes_.end());
    out.insert(out.end(), decos_.begin(), decos_.end());
    out.insert(out.end(), globals_.begin(), globals_.end());
    out.insert(out.end(), fn.begin(), fn.end());
    out[3] = next_;
    return out;
}

}  // namespace armsvr::shader::spv

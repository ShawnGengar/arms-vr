// shader_check <dir>: translates every <dir>/shader_*.bin (stage dumps made with ARMSVR_NVN_DUMP_SHADERS) to
// <dir>/shader_*.spv and prints only aggregate results (instruction counts, unsupported forms) — no game code.
// Validate the outputs with spirv-val from the Vulkan SDK.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

#include "gfx/shader/maxwell_decode.h"
#include "gfx/shader/maxwell_to_spirv.h"

int main(int argc, char** argv) {
    if (argc < 2) return std::puts("usage: shader_check <dump dir>"), 1;
    int failed = 0;
    for (const auto& e : std::filesystem::directory_iterator(argv[1])) {
        if (e.path().extension() != ".bin") continue;
        std::ifstream in(e.path(), std::ios::binary);
        const std::vector<std::uint8_t> code{std::istreambuf_iterator<char>(in), {}};
        if (code.size() < 0x80) continue;
        std::uint32_t sph0;
        std::memcpy(&sph0, code.data() + armsvr::shader::kNvnHeaderSize, 4);
        armsvr::shader::TranslateOptions opt;
        opt.stage = (sph0 & 0x1f) == 2 ? armsvr::shader::Stage::Fragment : armsvr::shader::Stage::Vertex;
        std::vector<std::uint32_t> spv;
        armsvr::shader::ShaderIO io;
        const bool ok = armsvr::shader::translate(code.data(), code.size(), opt, spv, io);
        failed += !ok;
        std::printf("%s: %s, %u instructions, %u unsupported, %zu words, ubo 0x%x in 0x%x out 0x%x tex 0x%x rt 0x%x\n",
                    e.path().filename().string().c_str(), ok ? "ok" : "FAILED", io.instructions, io.unsupported, spv.size(),
                    io.ubo_mask, io.inputs, io.outputs, io.tex_slots, io.color_outputs);
        for (const auto& n : io.notes) std::printf("    note: %s\n", n.c_str());
        auto out = e.path();
        out.replace_extension(".spv");
        std::ofstream(out, std::ios::binary).write(reinterpret_cast<const char*>(spv.data()), spv.size() * 4);
    }
    return failed;
}

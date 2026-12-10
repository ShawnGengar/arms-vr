#include "gfx/shader/maxwell_decode.h"

#include <array>

namespace armsvr::shader {
namespace {

struct Pattern {
    std::uint16_t mask, value;
    OpInfo info;
};
// Top 16 bits, MSB first; '-' = any bit. More specific patterns come first.
constexpr Pattern make(const char (&bits)[17], std::string_view name, Family f) {
    std::uint16_t m = 0, v = 0;
    for (int i = 0; i < 16; ++i) {
        m <<= 1, v <<= 1;
        if (bits[i] != '-') m |= 1, v |= bits[i] == '1';
    }
    return {m, v, {name, f}};
}
using F = Family;
constexpr Pattern kTable[] = {
    make("111000110000----", "EXIT", F::Control),        make("111000100100----", "BRA", F::Control),
    make("111000101001----", "SSY", F::Control),         make("111000101010----", "PBK", F::Control),
    make("111000110011----", "KIL", F::Control),         make("1111000011111---", "SYNC", F::Control),
    make("1111000011010---", "BRK", F::Control),         make("0101000010110---", "NOP", F::Misc),
    make("1111000011110---", "DEPBAR", F::Misc),         make("1111000010101---", "BAR", F::Misc),
    make("1111000011001---", "S2R", F::Move),
    make("1110111111011---", "ALD", F::Attribute),       make("1110111111110---", "AST", F::Attribute),
    make("1110111110010---", "LDC", F::Memory),          make("11100000--------", "IPA", F::Attribute),
    make("1110111011010---", "LDG", F::Memory),          make("1110111011011---", "STG", F::Memory),
    make("1110111101000---", "LDL", F::Memory),          make("1110111101010---", "STL", F::Memory),
    make("1110111101001---", "LDS", F::Memory),          make("1110111101011---", "STS", F::Memory),
    make("1101111100------", "TLD4S", F::Texture),       make("1101-01---------", "TLDS", F::Texture),
    make("1101-00---------", "TEXS", F::Texture),        make("110000----111---", "TEX", F::Texture),
    make("110010----111---", "TLD4", F::Texture),        make("11011111010-----", "TXQ", F::Texture),
    make("11011111011-----", "TMML", F::Texture),
    make("100-------------", "LD", F::Memory),           make("101-------------", "ST", F::Memory),
    make("010110011-------", "FFMA_RR", F::Float),       make("010010011-------", "FFMA_CR", F::Float),
    make("010100011-------", "FFMA_RC", F::Float),       make("0011001-1-------", "FFMA_IMM", F::Float),
    make("0101110001011---", "FADD_R", F::Float),        make("0100110001011---", "FADD_C", F::Float),
    make("0011100-01011---", "FADD_IMM", F::Float),      make("000010----------", "FADD32I", F::Float),
    make("0101110001101---", "FMUL_R", F::Float),        make("0100110001101---", "FMUL_C", F::Float),
    make("0011100-01101---", "FMUL_IMM", F::Float),      make("00011110--------", "FMUL32I", F::Float),
    make("0101110001100---", "FMNMX_R", F::Float),       make("0100110001100---", "FMNMX_C", F::Float),
    make("0011100-01100---", "FMNMX_IMM", F::Float),     make("0101000010000---", "MUFU", F::Float),
    make("0101110010010---", "RRO_R", F::Float),         make("0100110010010---", "RRO_C", F::Float),
    make("0011100-10010---", "RRO_IMM", F::Float),
    make("01011000--------", "FSET_R", F::Predicate),    make("01001000--------", "FSET_C", F::Predicate),
    make("0011000---------", "FSET_IMM", F::Predicate),
    make("010110111011----", "FSETP_R", F::Predicate),   make("010010111011----", "FSETP_C", F::Predicate),
    make("0011011-1011----", "FSETP_IMM", F::Predicate), make("010110110110----", "ISETP_R", F::Predicate),
    make("0011100-00000---", "BFE_IMM", F::Integer),     make("0101110000000---", "BFE_R", F::Integer),
    make("0100110000000---", "BFE_C", F::Integer),       make("0011011-0101----", "ISET_IMM", F::Predicate),
    make("010110110101----", "ISET_R", F::Predicate),    make("010010110101----", "ISET_C", F::Predicate),
    make("010010110110----", "ISETP_C", F::Predicate),   make("0011011-0110----", "ISETP_IMM", F::Predicate),
    make("0101000010100---", "CSETP", F::Predicate),
    make("0101000010010---", "PSETP", F::Predicate),     make("0101000010001---", "PSET", F::Predicate),
    make("0101110000100---", "IMNMX_R", F::Integer),     make("0100110000100---", "IMNMX_C", F::Integer),
    make("0011100-00100---", "IMNMX_IMM", F::Integer),
    make("0101110011000---", "IADD3_R", F::Integer),     make("0100110011000---", "IADD3_C", F::Integer),
    make("0011100-11000---", "IADD3_IMM", F::Integer),
    make("0101110000010---", "IADD_R", F::Integer),      make("0100110000010---", "IADD_C", F::Integer),
    make("0011100-00010---", "IADD_IMM", F::Integer),    make("0001110---------", "IADD32I", F::Integer),
    make("0101110000011---", "ISCADD_R", F::Integer),    make("0100110000011---", "ISCADD_C", F::Integer),
    make("0011100-00011---", "ISCADD_IMM", F::Integer),  make("0101110001001---", "SHL_R", F::Integer),
    make("0100110001001---", "SHL_C", F::Integer),       make("0011100-01001---", "SHL_IMM", F::Integer),
    make("0101110000101---", "SHR_R", F::Integer),       make("0100110000101---", "SHR_C", F::Integer),
    make("0011100-00101---", "SHR_IMM", F::Integer),     make("0101110001000---", "LOP_R", F::Integer),
    make("0100110001000---", "LOP_C", F::Integer),       make("0011100-01000---", "LOP_IMM", F::Integer),
    make("000001----------", "LOP32I", F::Integer),      make("0101101100------", "XMAD_RR", F::Integer),
    make("0100111---------", "XMAD_CR", F::Integer),
    make("0011011-00------", "XMAD_IMM", F::Integer),
    make("0101110010011---", "MOV_R", F::Move),          make("0100110010011---", "MOV_C", F::Move),
    make("0011100-10011---", "MOV_IMM", F::Move),        make("000000010000----", "MOV32I", F::Move),
    make("0101110010100---", "SEL_R", F::Move),          make("0100110010100---", "SEL_C", F::Move),
    make("0011100-10100---", "SEL_IMM", F::Move),
    make("0101110010101---", "F2F_R", F::Conversion),    make("0100110010101---", "F2F_C", F::Conversion),
    make("0011100-10101---", "F2F_IMM", F::Conversion),  make("0101110010110---", "F2I_R", F::Conversion),
    make("0100110010110---", "F2I_C", F::Conversion),    make("0011100-10110---", "F2I_IMM", F::Conversion),
    make("0101110010111---", "I2F_R", F::Conversion),    make("0100110010111---", "I2F_C", F::Conversion),
    make("0011100-10111---", "I2F_IMM", F::Conversion),  make("0101110011100---", "I2I_R", F::Conversion),
    make("0100110011100---", "I2I_C", F::Conversion),    make("0011100-11100---", "I2I_IMM", F::Conversion),
};
constexpr std::array<std::string_view, 16> kUnknownNames = {"?0", "?1", "?2", "?3", "?4", "?5", "?6", "?7",
                                                            "?8", "?9", "?A", "?B", "?C", "?D", "?E", "?F"};

}  // namespace

OpInfo classify(std::uint64_t word) {
    if (word == 0) return {"NOP", Family::Misc};
    const auto top = static_cast<std::uint16_t>(word >> 48);
    for (const Pattern& p : kTable)
        if ((top & p.mask) == p.value) return p.info;
    return {kUnknownNames[top >> 12], Family::Unknown};  // only the top nibble: callers key histograms by the raw bits
}

std::string_view family_name(Family f) {
    constexpr std::string_view n[] = {"unknown", "float", "integer", "conversion", "move", "predicate",
                                      "memory", "texture", "attribute", "control", "misc"};
    return n[static_cast<int>(f)];
}

}  // namespace armsvr::shader

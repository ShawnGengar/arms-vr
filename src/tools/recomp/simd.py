"""Advanced SIMD (NEON) translation for the A64 recompiler.

translate(i) handles data-processing encodings (vector and scalar forms), ldst(i) the structure
loads/stores. Both return a list of C++ statements, or None for encodings that are not supported
(the caller then emits rt::unimplemented_insn). Scalar forms reuse the vector helpers with N = 1.
All helpers live in src/recomp/rt_simd.h.
"""


def bits(v, hi, lo):
    return (v >> lo) & ((1 << (hi - lo + 1)) - 1)


def U(es):
    return {8: 'uint8_t', 16: 'uint16_t', 32: 'uint32_t', 64: 'uint64_t'}[es]


def S(es):
    return {8: 'int8_t', 16: 'int16_t', 32: 'int32_t', 64: 'int64_t'}[es]


def lanes(q, es):
    return (64 << q) // es


def vfp_expand(imm8, n):
    e = 8 if n == 32 else 11
    f = n - e - 1
    sign, b6 = imm8 >> 7 & 1, imm8 >> 6 & 1
    exp = ((b6 ^ 1) << (e - 1)) | ((((1 << (e - 3)) - 1) if b6 else 0) << 2) | ((imm8 >> 4) & 3)
    return (sign << (n - 1)) | (exp << f) | ((imm8 & 0xF) << (f - 4))


def translate(i):
    top = bits(i, 31, 30)
    b2824 = bits(i, 28, 24)
    if top == 0b01 and b2824 == 0b11110:
        return scalar_main(i)
    if top == 0b01 and b2824 == 0b11111:
        return scalar_indexed_or_shift(i)
    if bits(i, 31, 31) == 0 and b2824 == 0b01110:
        return vector_main(i)
    if bits(i, 31, 31) == 0 and b2824 == 0b01111:
        return vector_indexed_or_imm(i)
    return None


# ---------------------------------------------------------------------------------------------------
# vector, bits 28:24 = 01110

def vector_main(i):
    q, u, size = bits(i, 30, 30), bits(i, 29, 29), bits(i, 23, 22)
    rd, rn, rm = bits(i, 4, 0), bits(i, 9, 5), bits(i, 20, 16)
    b21, b10 = bits(i, 21, 21), bits(i, 10, 10)
    if not b21:
        if bits(i, 23, 21) == 0 and bits(i, 15, 15) == 0 and b10:
            return copy(i, q, u, rd, rn)
        if not u and bits(i, 15, 15) == 0 and bits(i, 11, 10) == 0b10:
            return permute(i, q, size, rd, rn, rm)
        if not u and bits(i, 15, 15) == 0 and bits(i, 11, 10) == 0:
            return tbl(i, q, rd, rn, rm)
        if u and bits(i, 23, 22) == 0 and bits(i, 15, 15) == 0 and not b10:
            return ext(i, q, rd, rn, rm)
        return None
    if b10:
        return three_same(i, q, u, size, rd, rn, rm, scalar=False)
    if bits(i, 11, 10) == 0b10:
        if bits(i, 20, 17) == 0b1000:
            return across(i, q, u, size, rd, rn)
        if bits(i, 20, 17) == 0b0000:
            return two_reg_misc(i, q, u, size, rd, rn, scalar=False)
    if bits(i, 11, 10) == 0:
        return three_different(i, q, u, size, rd, rn, rm)
    return None


def three_same(i, q, u, size, rd, rn, rm, scalar):
    opc = bits(i, 15, 11)
    args = f'c, {rd}, {rn}, {rm}'
    if opc == 0x03:  # logic
        if scalar:
            return None
        n = q + 1
        if not u:
            f = ['And', 'Bic', 'Orr', 'Orn'][size]
            return [f'vmap3<uint64_t, {n}>({args}, op::{f}{{}});']
        if size == 0:
            return [f'vmap3<uint64_t, {n}>({args}, op::Eor{{}});']
        f = ['', 'Bsl', 'Bit', 'Bif'][size]
        return [f'vmap3acc<uint64_t, {n}>({args}, op::{f}{{}});']
    if opc >= 0x18:  # floating point
        a, sz = size >> 1, size & 1
        if not scalar and q == 0 and sz == 1:
            return None
        es = 32 << sz
        n = 1 if scalar else lanes(q, es)
        T = U(es)
        key = (u, opc, a)
        fmap = {(0, 0x18, 0): 'FMaxnm', (0, 0x18, 1): 'FMinnm', (0, 0x1A, 0): 'FAdd', (0, 0x1A, 1): 'FSub',
                (0, 0x1B, 0): 'FMulx', (0, 0x1C, 0): 'FCeq', (0, 0x1E, 0): 'FMax', (0, 0x1E, 1): 'FMin',
                (0, 0x1F, 0): 'FRecps', (0, 0x1F, 1): 'FRsqrts', (1, 0x1A, 1): 'FAbd', (1, 0x1B, 0): 'FMul',
                (1, 0x1C, 0): 'FCge', (1, 0x1C, 1): 'FCgt', (1, 0x1D, 0): 'FAcge', (1, 0x1D, 1): 'FAcgt',
                (1, 0x1F, 0): 'FDiv'}
        if key in fmap:
            return [f'vmap3<{T}, {n}>({args}, op::{fmap[key]}{{}});']
        if (u, opc) == (0, 0x19):
            return [f'vmap3acc<{T}, {n}>({args}, op::{"FMls" if a else "FMla"}{{}});']
        pairs = {(1, 0x18, 0): 'FMaxnm', (1, 0x18, 1): 'FMinnm', (1, 0x1A, 0): 'FAdd', (1, 0x1E, 0): 'FMax',
                 (1, 0x1E, 1): 'FMin'}
        if key in pairs and not scalar:
            return [f'vpair<{T}, {n}>({args}, op::{pairs[key]}{{}});']
        return None
    # integer
    es = 8 << size
    if scalar and es != 64 and opc not in (0x01, 0x05, 0x16):
        return None
    if not scalar and q == 0 and es == 64:
        return None
    n = 1 if scalar else lanes(q, es)
    T = U(es) if u else S(es)
    if opc in (0x16,):
        if size not in (1, 2) or u > 1:
            return None
        return [f'vmap3<{S(es)}, {n}>({args}, op::Qdmulh<{"true" if u else "false"}>{{}});']
    simple = {0x00: 'Hadd', 0x01: 'Qadd', 0x02: 'Rhadd', 0x04: 'Hsub', 0x05: 'Qsub', 0x06: 'Cgt', 0x07: 'Cge',
              0x08: 'Shl', 0x0A: 'Rshl', 0x0C: 'Max', 0x0D: 'Min', 0x0E: 'Abd'}
    if opc in simple:
        return [f'vmap3<{T}, {n}>({args}, op::{simple[opc]}{{}});']
    if opc == 0x0F:
        return [f'vmap3acc<{T}, {n}>({args}, op::Aba{{}});']
    if opc == 0x10:
        return [f'vmap3<{U(es)}, {n}>({args}, op::{"Sub" if u else "Add"}{{}});']
    if opc == 0x11:
        return [f'vmap3<{U(es)}, {n}>({args}, op::{"Ceq" if u else "Ctst"}{{}});']
    if opc == 0x12:
        return [f'vmap3acc<{U(es)}, {n}>({args}, op::{"Mls" if u else "Mla"}{{}});']
    if opc == 0x13:
        if u:
            return [f'vmap3<uint8_t, {n}>({args}, op::Pmul{{}});'] if size == 0 else None
        return [f'vmap3<{U(es)}, {n}>({args}, op::Mul{{}});']
    if opc in (0x14, 0x15) and not scalar:
        return [f'vpair<{T}, {n}>({args}, op::{"Max" if opc == 0x14 else "Min"}{{}});']
    if opc == 0x17 and not u and not scalar:
        return [f'vpair<{U(es)}, {n}>({args}, op::Add{{}});']
    return None


def three_different(i, q, u, size, rd, rn, rm):
    """Widening/narrowing three-different (SMULL, UADDL, ...). The widened half is Vn/Vm low (Q=0) or high (Q=1)."""
    opc = bits(i, 15, 12)
    if size == 3:
        return None
    es = 8 << size
    T = U(es) if u else S(es)
    hi = q
    args = f'c, {rd}, {rn}, {rm}, {hi}'
    wide = {0: 'Add', 2: 'Sub', 4: 'Add', 6: 'Sub'}
    if opc in (0, 2):  # SADDL/SSUBL: long
        return [f'vlong3<{T}, {64 // es}>({args}, op::{wide[opc]}{{}});']
    if opc in (1, 3):  # SADDW/SSUBW: wide
        return [f'vwide3<{T}, {64 // es}>({args}, op::{wide[opc - 1]}{{}});']
    if opc == 7 and not u and False:
        return None
    if opc == 0b1100:  # SMULL/UMULL
        return [f'vlong3<{T}, {64 // es}>({args}, op::Mul{{}});']
    if opc in (0b1000, 0b1010):  # SMLAL/UMLAL, SMLSL/UMLSL
        return [f'vlong3acc<{T}, {64 // es}>({args}, op::{"Mlal" if opc == 0b1000 else "Mlsl"}{{}});']
    if opc == 0b0111:  # SABDL/UABDL
        return [f'vlong3<{T}, {64 // es}>({args}, op::Abd{{}});']
    if opc == 0b0101:  # SABAL/UABAL
        return [f'vlong3acc<{T}, {64 // es}>({args}, op::Abal{{}});']
    return None


def two_reg_misc(i, q, u, size, rd, rn, scalar):
    opc = bits(i, 16, 12)
    a = size >> 1
    args = f'c, {rd}, {rn}'

    def lanes_for(es):
        return 1 if scalar else lanes(q, es)

    if opc >= 0x18 or (opc in (0x0C, 0x0D, 0x0E, 0x0F) and a) or opc in (0x16, 0x17):
        # floating point forms
        sz = size & 1
        if opc in (0x16, 0x17):
            return None  # FCVTN/FCVTL: precision conversion not needed so far
        if not scalar and q == 0 and sz == 1:
            return None
        es = 32 << sz
        n = lanes_for(es)
        T = U(es)
        fa = (u, opc, a)
        if opc in (0x0C, 0x0D, 0x0E):
            if not a:
                return None
            f = {(0, 0x0C): 'FCgt', (1, 0x0C): 'FCge', (0, 0x0D): 'FCeq', (1, 0x0D): 'FCle', (0, 0x0E): 'FClt'}.get((u, opc))
            return [f'vmap2<{T}, {n}>({args}, op::Z<op::{f}>{{}});'] if f else None
        if opc == 0x0F and a:
            f = 'FAbs' if not u else 'FNeg'
            return [f'vmap2<{T}, {n}>({args}, op::{f}{{}});']
        rmode = {(0, 0x18, 0): 0, (1, 0x18, 0): 4, (0, 0x18, 1): 1, (0, 0x19, 0): 2, (0, 0x19, 1): 3}
        if fa in rmode:
            return [f'vmap2<{T}, {n}>({args}, op::Frint<{rmode[fa]}>{{}});']
        if (u, opc, a) == (1, 0x19, 0) or (u, opc, a) == (1, 0x19, 1):  # FRINTX / FRINTI: current mode = nearest-even
            return [f'vmap2<{T}, {n}>({args}, op::Frint<0>{{}});']
        cvt = {(0x1A, 0): 0, (0x1A, 1): 1, (0x1B, 0): 2, (0x1B, 1): 3, (0x1C, 0): 4}
        if (opc, a) in cvt:
            return [f'vmap2<{T}, {n}>({args}, op::FcvtInt<{"false" if u else "true"}, {cvt[(opc, a)]}>{{}});']
        if opc == 0x1D and not a:
            return [f'vmap2<{T}, {n}>({args}, op::{"Ucvtf" if u else "Scvtf"}{{}});']
        if opc == 0x1D and a:
            return [f'vmap2<{T}, {n}>({args}, op::{"Frsqrte" if u else "Frecpe"}{{}});']
        if opc == 0x1F and a and u:
            return [f'vmap2<{T}, {n}>({args}, op::FSqrt{{}});']
        if opc == 0x1F and a and not u and scalar:
            return None
        return None
    es = 8 << size
    n = lanes_for(es)
    if scalar:
        if es != 64 and opc not in (0x07, 0x03, 0x14):
            return None
    elif q == 0 and es == 64 and opc not in (0x12, 0x14, 0x13):
        return None
    T, Ts = U(es), S(es)
    if opc == 0x00:  # REV64 / REV32
        return [f'vrev<{T}, {n}, {64 if not u else 32}>({args});'] if size <= (2 if not u else 1) else None
    if opc == 0x01 and not u and size == 0:
        return [f'vrev<uint8_t, {n}, 16>({args});']
    if opc == 0x04:
        return [f'vmap2<{Ts if not u else T}, {n}>({args}, op::{"Clz" if u else "Cls"}{{}});'] if size < 3 else None
    if opc == 0x05:
        if not u:
            return [f'vmap2<uint8_t, {n}>({args}, op::Cnt{{}});'] if size == 0 else None
        if size == 0:
            return [f'vmap2<uint64_t, {q + 1}>({args}, op::Not{{}});']
        if size == 1:
            return [f'vmap2<uint8_t, {n}>({args}, op::Rbit{{}});']
        return None
    if opc == 0x08:
        return [f'vmap2<{Ts}, {n}>({args}, op::Z<op::{"Cge" if u else "Cgt"}>{{}});']
    if opc == 0x09:
        return [f'vmap2<{Ts}, {n}>({args}, op::Z<op::{"Cle" if u else "Ceq"}>{{}});']
    if opc == 0x0A and not u:
        return [f'vmap2<{Ts}, {n}>({args}, op::Z<op::Clt>{{}});']
    if opc == 0x0B:
        return [f'vmap2<{Ts}, {n}>({args}, op::{"Neg" if u else "Abs"}{{}});']
    if opc == 0x07:
        return [f'vmap2<{Ts}, {n}>({args}, op::{"Sqneg" if u else "Sqabs"}{{}});']
    if opc == 0x03:  # SUQADD / USQADD
        return None
    if opc in (0x02, 0x06) and not scalar:  # SADDLP / UADDLP, SADALP / UADALP
        if size == 3:
            return None
        Tn = U(es) if u else S(es)
        return [f'vpairlong<{Tn}, {lanes(q, es)}>({args}, {"true" if opc == 0x06 else "false"});']
    if opc == 0x12 and not scalar:  # XTN / XTN2 (u=0) / SQXTUN (u=1)
        if size == 3:
            return None
        if not u:
            return [f'vxtn<{U(es * 2)}, {64 // es}>({args}, {q});']
        return [f'vqxtun<{S(es * 2)}, {64 // es}>({args}, {q});']
    if opc == 0x14 and not scalar:  # SQXTN / UQXTN
        if size == 3:
            return None
        return [f'vqxtn<{U(es * 2) if u else S(es * 2)}, {64 // es}>({args}, {q});']
    if opc == 0x13 and u and not scalar:  # SHLL
        if size == 3:
            return None
        return [f'vshll<{U(es)}, {64 // es}>({args}, {es}, {q});']
    return None


def across(i, q, u, size, rd, rn):
    opc = bits(i, 16, 12)
    es = 8 << size
    if size == 3 or (q == 0 and size == 2):
        return None
    n = lanes(q, es)
    T = U(es) if u else S(es)
    args = f'c, {rd}, {rn}'
    if opc == 0x1B and not u:
        return [f'vreduce<{U(es)}, {n}>({args}, op::Add{{}});']
    if opc == 0x0A:
        return [f'vreduce<{T}, {n}>({args}, op::Max{{}});']
    if opc == 0x1A:
        return [f'vreduce<{T}, {n}>({args}, op::Min{{}});']
    if opc == 0x03:  # SADDLV / UADDLV
        return [f'vreduce_long<{T}, {n}>({args});']
    return None


def copy(i, q, u, rd, rn):
    imm5, imm4 = bits(i, 20, 16), bits(i, 14, 11)
    if imm5 & 0xF == 0 and imm5 != 0b10000:
        return None
    k = (imm5 & -imm5).bit_length() - 1  # lowest set bit: element size 8 << k
    if k > 3:
        return None
    es = 8 << k
    idx = imm5 >> (k + 1)
    if u:  # INS (element)
        if not q:
            return None
        return [f'ins_elem<{U(es)}>(c, {rd}, {idx}, {rn}, {imm4 >> k});']
    if imm4 == 0b0000:  # DUP (element)
        if q == 0 and es == 64:
            return None
        return [f'dup_elem<{U(es)}, {lanes(q, es)}>(c, {rd}, {rn}, {idx});']
    if imm4 == 0b0001:  # DUP (general)
        if q == 0 and es == 64:
            return None
        src = f'c.x[{rn}]' if rn != 31 else '0ull'
        return [f'dup_gen<{U(es)}, {lanes(q, es)}>(c, {rd}, {U(es)}({src}));']
    if imm4 == 0b0011 and q:  # INS (general)
        src = f'c.x[{rn}]' if rn != 31 else '0ull'
        return [f'ins_gen<{U(es)}>(c, {rd}, {idx}, {U(es)}({src}));']
    if imm4 == 0b0111:  # UMOV
        if (es == 64) != bool(q):
            return None
        return [f'{{ const uint64_t v = vget<{U(es)}>(c.v[{rn}], {idx}); ' + (f'c.x[{rd}] = v; }}' if rd != 31 else '(void)v; }')]
    if imm4 == 0b0101:  # SMOV
        if es == 64 or (q == 0 and es == 32):
            return None
        if rd == 31:
            return ['/* smov to xzr */']
        ext = f'uint64_t(int64_t({S(es)}(vget<{U(es)}>(c.v[{rn}], {idx}))))' if q else \
              f'uint32_t(int32_t({S(es)}(vget<{U(es)}>(c.v[{rn}], {idx}))))'
        return [f'c.x[{rd}] = {ext};']
    return None


def permute(i, q, size, rd, rn, rm):
    opc = bits(i, 14, 12)
    es = 8 << size
    if q == 0 and es == 64:
        return None
    n = lanes(q, es)
    name = {1: 'uzp', 2: 'trn', 3: 'zip', 5: 'uzp', 6: 'trn', 7: 'zip'}.get(opc)
    if not name:
        return None
    return [f'v{name}<{U(es)}, {n}>(c, {rd}, {rn}, {rm}, {opc >> 2});']


def ext(i, q, rd, rn, rm):
    imm4 = bits(i, 14, 11)
    if not q and imm4 >= 8:
        return None
    return [f'vext(c, {rd}, {rn}, {rm}, {imm4}, {q});']


def tbl(i, q, rd, rn, rm):
    return [f'vtbl(c, {rd}, {rn}, {rm}, {bits(i, 14, 13) + 1}, {q}, {bits(i, 12, 12)});']


# ---------------------------------------------------------------------------------------------------
# vector, bits 28:24 = 01111: by-element, modified immediate, shift by immediate

def vector_indexed_or_imm(i):
    q, u, size = bits(i, 30, 30), bits(i, 29, 29), bits(i, 23, 22)
    rd, rn = bits(i, 4, 0), bits(i, 9, 5)
    if bits(i, 10, 10) == 0:
        return indexed(i, q, u, size, rd, rn, scalar=False)
    if bits(i, 22, 19) == 0:
        return mod_imm(i, q, rd)
    return shift_imm(i, q, u, rd, rn, scalar=False)


def indexed(i, q, u, size, rd, rn, scalar):
    opc = bits(i, 15, 12)
    l, m_, h = bits(i, 21, 21), bits(i, 20, 20), bits(i, 11, 11)
    rm_low = bits(i, 19, 16)
    fp_ops = {0x1: ('FMla', True), 0x5: ('FMls', True), 0x9: ('FMul' if not u else 'FMulx', False)}
    if opc in fp_ops and size >= 2:
        name, acc = fp_ops[opc]
        sz = size & 1
        if sz == 0:
            es, idx, rm = 32, (h << 1) | l, (m_ << 4) | rm_low
        else:
            if l:
                return None
            es, idx, rm = 64, h, (m_ << 4) | rm_low
        if not scalar and q == 0 and sz == 1:
            return None
        n = 1 if scalar else lanes(q, es)
        helper = 'vmap_elem_acc' if acc else 'vmap_elem'
        return [f'{helper}<{U(es)}, {n}>(c, {rd}, {rn}, {rm}, {idx}, op::{name}{{}});']
    if scalar:
        return None
    if size == 1:
        es, idx, rm = 16, (h << 2) | (l << 1) | m_, rm_low
    elif size == 2:
        es, idx, rm = 32, (h << 1) | l, (m_ << 4) | rm_low
    else:
        return None
    n = lanes(q, es)
    T = U(es)
    if opc == 0x8 and not u:
        return [f'vmap_elem<{T}, {n}>(c, {rd}, {rn}, {rm}, {idx}, op::Mul{{}});']
    if opc == 0x0 and u:
        return [f'vmap_elem_acc<{T}, {n}>(c, {rd}, {rn}, {rm}, {idx}, op::Mla{{}});']
    if opc == 0x4 and u:
        return [f'vmap_elem_acc<{T}, {n}>(c, {rd}, {rn}, {rm}, {idx}, op::Mls{{}});']
    if opc in (0xC, 0xD) and not u:
        return [f'vmap_elem<{S(es)}, {n}>(c, {rd}, {rn}, {rm}, {idx}, op::Qdmulh<{"true" if opc == 0xD else "false"}>{{}});']
    if opc in (0xA, 0x2, 0x6):  # SMULL/UMULL, SMLAL/UMLAL, SMLSL/UMLSL by element
        Ts = U(es) if u else S(es)
        if opc == 0xA:
            return [f'vlong_elem<{Ts}, {64 // es}>(c, {rd}, {rn}, {rm}, {idx}, {q}, op::Mul{{}});']
        return [f'vlong_elem_acc<{Ts}, {64 // es}>(c, {rd}, {rn}, {rm}, {idx}, {q}, op::{"Mlal" if opc == 0x2 else "Mlsl"}{{}});']
    return None


def mod_imm(i, q, rd):
    op, cmode, o2 = bits(i, 29, 29), bits(i, 15, 12), bits(i, 11, 11)
    imm8 = (bits(i, 18, 16) << 5) | bits(i, 9, 5)
    if o2:
        return None
    mask64 = (1 << 64) - 1
    if cmode < 0b1000 or (cmode & 0b1100) == 0b1000:
        # shifted immediate: 32-bit (cmode 0xxx) or 16-bit (cmode 10xx)
        if cmode < 0b1000:
            shift = 8 * (cmode >> 1)
            val32 = imm8 << shift
            rep = val32 | (val32 << 32)
        else:
            shift = 8 * ((cmode >> 1) & 1)
            val16 = imm8 << shift
            rep = val16 * 0x0001000100010001
        if cmode & 1:  # ORR / BIC
            f = 'Bic' if op else 'Orr'
            return [f'vmovi_acc(c, {rd}, 0x{rep:x}ull, {q}, op::{f}{{}});']
        if op:
            rep = ~rep & mask64
        return [f'vmovi(c, {rd}, 0x{rep:x}ull, {q});']
    if cmode in (0b1100, 0b1101):  # MSL: shifting ones
        sh = 8 if cmode == 0b1100 else 16
        val32 = (imm8 << sh) | ((1 << sh) - 1)
        rep = val32 | (val32 << 32)
        if op:
            rep = ~rep & mask64
        return [f'vmovi(c, {rd}, 0x{rep:x}ull, {q});']
    if cmode == 0b1110:
        if not op:
            return [f'vmovi(c, {rd}, 0x{imm8 * 0x0101010101010101:x}ull, {q});']
        rep = 0
        for b in range(8):
            if imm8 >> b & 1:
                rep |= 0xFF << (8 * b)
        return [f'vmovi(c, {rd}, 0x{rep:x}ull, {q});']
    if cmode == 0b1111:
        if not op:
            v = vfp_expand(imm8, 32)
            return [f'vmovi(c, {rd}, 0x{v | (v << 32):x}ull, {q});']
        if not q:
            return None
        return [f'vmovi2(c, {rd}, 0x{vfp_expand(imm8, 64):x}ull, 0x{vfp_expand(imm8, 64):x}ull);']
    return None


def shift_imm(i, q, u, rd, rn, scalar):
    immh, immb, opc = bits(i, 22, 19), bits(i, 18, 16), bits(i, 15, 11)
    imm = (immh << 3) | immb
    k = immh.bit_length() - 1  # element size 8 << k
    es = 8 << k
    if not scalar and q == 0 and es == 64:
        return None
    n = 1 if scalar else lanes(q, es)
    if scalar and es != 64:
        return None
    left, right = imm - es, 2 * es - imm
    T = U(es) if u else S(es)
    args = f'c, {rd}, {rn}'
    if opc == 0x00:
        return [f'vshr<{T}, {n}>({args}, {right}, false, false);']
    if opc == 0x02:
        return [f'vshr<{T}, {n}>({args}, {right}, false, true);']
    if opc == 0x04:
        return [f'vshr<{T}, {n}>({args}, {right}, true, false);']
    if opc == 0x06:
        return [f'vshr<{T}, {n}>({args}, {right}, true, true);']
    if opc == 0x08 and u:
        return [f'vsri<{U(es)}, {n}>({args}, {right});']
    if opc == 0x0A:
        return [f'vsli<{U(es)}, {n}>({args}, {left});'] if u else [f'vshl<{U(es)}, {n}>({args}, {left});']
    if opc == 0x0E and not scalar:
        return [f'vqshl_imm<{T}, {n}>({args}, {left});']
    if scalar:
        if opc in (0x1C, 0x1F):
            pass
        else:
            return None
    if opc in (0x10, 0x11) and not u and not scalar:  # SHRN / RSHRN
        if es == 64:
            return None
        return [f'vshrn<{U(es * 2)}, {64 // es}>({args}, {right}, {q}, {"true" if opc == 0x11 else "false"});']
    if opc == 0x14 and not scalar:  # SSHLL / USHLL (SXTL / UXTL when the shift is 0)
        if es == 64:
            return None
        return [f'vshll<{U(es)}, {64 // es}>({args}, {left}, {q});'] if u else \
               [f'vshll_s<{S(es)}, {64 // es}>({args}, {left}, {q});']
    if opc in (0x1C, 0x1F):  # SCVTF/UCVTF and FCVTZS/FCVTZU, fixed point
        if es not in (32, 64) or immh == 1:
            return None
        n = 1 if scalar else lanes(q, es)
        fb = right
        if opc == 0x1C:
            return [f'vmap2<{U(es)}, {n}>({args}, op::FixedToFp<{"false" if u else "true"}>{{{fb}}});']
        return [f'vmap2<{U(es)}, {n}>({args}, op::FpToFixed<{"false" if u else "true"}>{{{fb}}});']
    return None


# ---------------------------------------------------------------------------------------------------
# scalar forms (bits 31:30 = 01)

def scalar_main(i):
    u, size = bits(i, 29, 29), bits(i, 23, 22)
    rd, rn, rm = bits(i, 4, 0), bits(i, 9, 5), bits(i, 20, 16)
    b21, b10 = bits(i, 21, 21), bits(i, 10, 10)
    if not b21:
        if bits(i, 23, 21) == 0 and bits(i, 15, 15) == 0 and b10 and not u and bits(i, 14, 11) == 0:  # DUP (element)
            imm5 = bits(i, 20, 16)
            k = (imm5 & -imm5).bit_length() - 1 if imm5 else 9
            if k > 3:
                return None
            es = 8 << k
            return [f'dup_elem<{U(es)}, 1>(c, {rd}, {rn}, {imm5 >> (k + 1)});']
        return None
    if b10:
        return three_same(i, 1, u, size, rd, rn, rm, scalar=True)
    if bits(i, 11, 10) == 0b10:
        if bits(i, 20, 17) == 0b0000:
            return two_reg_misc(i, 1, u, size, rd, rn, scalar=True)
        if bits(i, 20, 17) == 0b1000:
            return scalar_pairwise(i, u, size, rd, rn)
    return None


def scalar_pairwise(i, u, size, rd, rn):
    opc = bits(i, 16, 12)
    if opc == 0x1B and not u and size == 3:  # ADDP Dd, Vn.2D
        return [f'vpair<uint64_t, 2>(c, {rd}, {rn}, {rn}, op::Add{{}});']
    a, sz = size >> 1, size & 1
    if u:
        fmap = {(0x0C, 0): 'FMaxnm', (0x0C, 1): 'FMinnm', (0x0D, 0): 'FAdd', (0x0F, 0): 'FMax', (0x0F, 1): 'FMin'}
        name = fmap.get((opc, a))
        if name:
            es = 32 << sz
            return [f'vpair_scalar<{U(es)}>(c, {rd}, {rn}, op::{name}{{}});']
    return None


def scalar_indexed_or_shift(i):
    u, size = bits(i, 29, 29), bits(i, 23, 22)
    rd, rn = bits(i, 4, 0), bits(i, 9, 5)
    if bits(i, 10, 10) == 0:
        return indexed(i, 1, u, size, rd, rn, scalar=True)
    if bits(i, 22, 19) == 0:
        return None
    return shift_imm(i, 1, u, rd, rn, scalar=True)


# ---------------------------------------------------------------------------------------------------
# structure loads/stores (LD1..LD4 / ST1..ST4: multiple structures and single structure)

def ldst(i):
    q, l = bits(i, 30, 30), bits(i, 22, 22)
    rt, rn = bits(i, 4, 0), bits(i, 9, 5)
    size = bits(i, 11, 10)
    base = f'c.x[{rn}]' if rn != 31 else 'c.sp'
    post = bits(i, 23, 23)
    rm = bits(i, 20, 16)
    if bits(i, 29, 24) == 0b001100:  # multiple structures
        if bits(i, 21, 21):
            return None
        opc = bits(i, 15, 12)
        info = {0b0000: (4, 4), 0b0010: (1, 4), 0b0100: (3, 3), 0b0110: (1, 3), 0b0111: (1, 1), 0b1000: (2, 2),
                0b1010: (1, 2)}.get(opc)  # opcode -> (selem, nregs)
        if info is None:
            return None
        selem, nregs = info
        es = 8 << size
        if selem > 1 and q == 0 and es == 64:
            return None
        nbytes = (8 << q) * nregs
        stmts = [f'{{ const uint64_t a = {base};',
                 f'{"vld_multi" if l else "vst_multi"}<{U(es)}, {lanes(q, es)}>(c, m, {rt}, a, {selem}, {nregs});']
        if post:
            inc = f'{nbytes}ull' if rm == 31 else (f'c.x[{rm}]' if rm != 31 else '0ull')
            stmts.append(f'{"c.sp" if rn == 31 else f"c.x[{rn}]"} = a + {inc};')
        return [' '.join(stmts) + ' }']
    if bits(i, 29, 24) == 0b001101:  # single structure
        r, opc, s = bits(i, 21, 21), bits(i, 15, 13), bits(i, 12, 12)
        selem = ((opc & 1) << 1 | r) + 1
        if opc >> 1 == 0b11 or opc == 0b110 or opc == 0b111:
            pass
        kind = opc >> 1  # 0: 8-bit, 1: 16-bit, 2: 32/64-bit, 3: replicate
        if kind == 3:  # LDnR
            if not l or s:
                return None
            es = 8 << size
            if q == 0 and es == 64:
                return None
            nb = selem * (es // 8)
            stmts = [f'{{ const uint64_t a = {base}; vld_rep<{U(es)}, {lanes(q, es)}>(c, m, {rt}, a, {selem});']
        else:
            if kind == 0:
                es, idx = 8, (q << 3) | (s << 2) | size
            elif kind == 1:
                if size & 1:
                    return None
                es, idx = 16, (q << 2) | (s << 1) | (size >> 1)
            else:
                if size == 0:
                    es, idx = 32, (q << 1) | s
                elif size == 1 and not s:
                    es, idx = 64, q
                else:
                    return None
            nb = selem * (es // 8)
            stmts = [f'{{ const uint64_t a = {base}; {"vld_lane" if l else "vst_lane"}<{U(es)}>(c, m, {rt}, {idx}, a, {selem});']
        if post:
            inc = f'{nb}ull' if rm == 31 else f'c.x[{rm}]'
            stmts.append(f'{"c.sp" if rn == 31 else f"c.x[{rn}]"} = a + {inc};')
        return [' '.join(stmts) + ' }']
    return None

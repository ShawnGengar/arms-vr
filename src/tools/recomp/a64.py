"""AArch64 (A64, ARMv8.0 user mode) decoder + C++ code generator.

translate(insn, pc, fx) returns a list of C++ statements for one instruction, or None if the
encoding is not supported yet (the caller then emits rt::unimplemented_insn). `fx` is the function
context (branch target resolution, direct-call naming).

Conventions in the generated code: `c` = GuestContext&, `m` = GuestMemory&, helpers in armsvr::rt.
Register 31 is SP or XZR depending on the operand (see r()/w()).
"""


import simd


def bits(v, hi, lo):
    return (v >> lo) & ((1 << (hi - lo + 1)) - 1)


def sext(v, n):
    return v - (1 << n) if (v >> (n - 1)) & 1 else v


def T(sf):
    return 'uint64_t' if sf else 'uint32_t'


def mask(n):
    return (1 << n) - 1


def lit(v, sf):
    v &= mask(64 if sf else 32)
    return f'0x{v:x}ull' if sf else f'0x{v:x}u'


def r(n, sf, sp=False):
    if n == 31:
        base = 'c.sp' if sp else '0ull'
    else:
        base = f'c.x[{n}]'
    return base if sf else f'uint32_t({base})'


def w(n, sf, expr, sp=False):
    if n == 31:
        return f'c.sp = {T(sf)}({expr});' if sp else f'(void)({expr});'
    return f'c.x[{n}] = {T(sf)}({expr});'


def shifted(v, sf, typ, amount):
    t = T(sf)
    if amount == 0 and typ != 3:
        return v
    return [f'{t}({v} << {amount})', f'{t}({v} >> {amount})', f'asr<{t}>({v}, {amount})',
            f'ror<{t}>({v}, {amount})'][typ]


def ror_n(x, rot, n):
    rot %= n
    return ((x >> rot) | (x << (n - rot))) & mask(n) if rot else x


def replicate(x, esize, n):
    out = 0
    for i in range(0, n, esize):
        out |= x << i
    return out


def decode_bit_masks(nbit, imms, immr, immediate, m):
    combined = (nbit << 6) | (~imms & 0x3F)
    length = combined.bit_length() - 1
    if length < 1:
        return None
    levels = mask(length)
    if immediate and (imms & levels) == levels:
        return None
    s, rr = imms & levels, immr & levels
    d = (s - rr) & levels
    esize = 1 << length
    if esize > m:
        return None
    welem, telem = mask(s + 1), mask(d + 1)
    return replicate(ror_n(welem, rr, esize), esize, m), replicate(telem, esize, m)


def vfp_expand(imm8, n):
    e = 8 if n == 32 else 11
    f = n - e - 1
    sign, b6 = imm8 >> 7 & 1, imm8 >> 6 & 1
    exp = ((b6 ^ 1) << (e - 1)) | ((mask(e - 3) if b6 else 0) << 2) | ((imm8 >> 4) & 3)
    return (sign << (n - 1)) | (exp << f) | ((imm8 & 0xF) << (f - 4))


# ----------------------------------------------------------------------------------------------
# Branch targets (first pass: labels inside the function)

def branch_target(i, pc):
    """Returns (kind, target) for PC-relative branches, else None. kind in b, bl, cond."""
    if bits(i, 30, 26) == 0b00101:
        return ('bl' if i >> 31 else 'b'), pc + sext(bits(i, 25, 0), 26) * 4
    if bits(i, 31, 24) == 0b01010100 and not (i >> 4) & 1:
        return 'cond', pc + sext(bits(i, 23, 5), 19) * 4
    if bits(i, 30, 25) == 0b011010:
        return 'cond', pc + sext(bits(i, 23, 5), 19) * 4
    if bits(i, 30, 25) == 0b011011:
        return 'cond', pc + sext(bits(i, 18, 5), 14) * 4
    return None


def is_indirect_jump(i):
    return bits(i, 31, 25) == 0b1101011 and bits(i, 24, 21) == 0b0000 and bits(i, 20, 16) == 0b11111


# ----------------------------------------------------------------------------------------------

def translate(i, pc, fx):
    op0 = bits(i, 28, 25)
    if op0 in (0b1000, 0b1001):
        return dp_imm(i, pc)
    if op0 in (0b1010, 0b1011):
        return branch_sys(i, pc, fx)
    if op0 & 0b0101 == 0b0100:
        return load_store(i, pc)
    if op0 & 0b0111 == 0b0101:
        return dp_reg(i)
    if op0 & 0b0111 == 0b0111:
        return fp_simd(i)
    return None


# ---- data processing, immediate ----------------------------------------------------------------

def dp_imm(i, pc):
    op = bits(i, 25, 23)
    sf = i >> 31
    rd, rn = bits(i, 4, 0), bits(i, 9, 5)
    if op in (0b000, 0b001):  # ADR / ADRP
        imm = sext((bits(i, 23, 5) << 2) | bits(i, 30, 29), 21)
        val = (pc & ~0xFFF) + (imm << 12) if i >> 31 else pc + imm
        return [w(rd, 1, lit(val, 1))]
    if op == 0b010:  # ADD/SUB immediate
        sub, setf, sh = i >> 30 & 1, i >> 29 & 1, i >> 22 & 1
        imm = bits(i, 21, 10) << (12 if sh else 0)
        t, a = T(sf), r(rn, sf, sp=True)
        if setf:
            b = lit(~imm if sub else imm, sf)
            return [f'{{ {t} res = adds<{t}>({a}, {b}, {sub}, c.nzcv); {w(rd, sf, "res")} }}']
        return [w(rd, sf, f'{a} {"-" if sub else "+"} {lit(imm, sf)}', sp=True)]
    if op == 0b100:  # logical immediate
        opc, nbit = bits(i, 30, 29), i >> 22 & 1
        if not sf and nbit:
            return None
        masks = decode_bit_masks(nbit, bits(i, 15, 10), bits(i, 21, 16), True, 64 if sf else 32)
        if masks is None:
            return None
        t, a, imm = T(sf), r(rn, sf), lit(masks[0], sf)
        expr = f'{a} {["&", "|", "^", "&"][opc]} {imm}'
        if opc == 3:
            return [f'{{ {t} res = {t}({expr}); c.nzcv = nz<{t}>(res); {w(rd, sf, "res")} }}']
        return [w(rd, sf, expr, sp=True)]
    if op == 0b101:  # move wide
        opc, hw = bits(i, 30, 29), bits(i, 22, 21)
        if opc == 1 or (not sf and hw > 1):
            return None
        sh, imm = hw * 16, bits(i, 20, 5)
        if opc == 0:
            return [w(rd, sf, lit(~(imm << sh), sf))]
        if opc == 2:
            return [w(rd, sf, lit(imm << sh, sf))]
        return [w(rd, sf, f'({r(rd, sf)} & {lit(~(0xFFFF << sh), sf)}) | {lit(imm << sh, sf)}')]
    if op == 0b110:  # bitfield
        opc, nbit, immr, imms = bits(i, 30, 29), i >> 22 & 1, bits(i, 21, 16), bits(i, 15, 10)
        if opc == 3 or nbit != sf or (not sf and (immr > 31 or imms > 31)):
            return None
        n = 64 if sf else 32
        masks = decode_bit_masks(nbit, imms, immr, False, n)
        if masks is None:
            return None
        wm, tm = masks
        t, src = T(sf), r(rn, sf)
        rot = f'ror<{t}>({src}, {immr})' if immr else src
        if opc == 2:  # UBFM
            return [w(rd, sf, f'{rot} & {lit(wm & tm, sf)}')]
        if opc == 0:  # SBFM
            top = f'{t}(0) - {t}(({src} >> {imms}) & 1)'
            return [w(rd, sf, f'(({top}) & {lit(~tm, sf)}) | ({rot} & {lit(wm & tm, sf)})')]
        dst = r(rd, sf)  # BFM
        bot = f'(({dst} & {lit(~wm, sf)}) | ({rot} & {lit(wm, sf)}))'
        return [w(rd, sf, f'({dst} & {lit(~tm, sf)}) | ({bot} & {lit(tm, sf)})')]
    if op == 0b111:  # EXTR
        if bits(i, 30, 29) or (i >> 22 & 1) != sf or bits(i, 21, 21):
            return None
        lsb, rm = bits(i, 15, 10), bits(i, 20, 16)
        if not sf and lsb > 31:
            return None
        if lsb == 0:
            return [w(rd, sf, r(rm, sf))]
        n = 64 if sf else 32
        return [w(rd, sf, f'({r(rm, sf)} >> {lsb}) | ({r(rn, sf)} << {n - lsb})')]
    return None


# ---- branches, exceptions, system --------------------------------------------------------------

def branch_sys(i, pc, fx):
    bt = branch_target(i, pc)
    if bt:
        kind, target = bt
        if kind == 'bl':
            return [f'c.x[30] = 0x{pc + 4:x}ull;', f'c.pc = 0x{pc:x}ull;', fx.call(target)]
        if kind == 'b':
            return [fx.jump(target)]
        return [f'if ({cond_expr(i)}) {fx.jump(target)}']
    if bits(i, 31, 25) == 0b1101011:  # unconditional branch (register)
        opc, op2, op3, op4, rn = bits(i, 24, 21), bits(i, 20, 16), bits(i, 15, 10), bits(i, 4, 0), bits(i, 9, 5)
        if op2 != 0b11111 or op3 or op4:
            return None
        if opc == 0b0000:  # BR
            return fx.indirect_jump(r(rn, 1))
        if opc == 0b0001:  # BLR (read the target before LR changes)
            return [f'{{ uint64_t tgt = {r(rn, 1)}; c.x[30] = 0x{pc + 4:x}ull; c.pc = 0x{pc:x}ull; rt::call(c, m, tgt); }}']
        if opc == 0b0010:  # RET
            return ['return;']
        return None
    if bits(i, 31, 24) == 0b11010100:  # exception generation
        opc, ll, imm = bits(i, 23, 21), bits(i, 1, 0), bits(i, 20, 5)
        if opc == 0 and ll == 1:
            return [f'rt::svc(c, 0x{pc:x}ull, 0x{imm:x});']
        if opc == 1 and ll == 0:
            return [f'rt::brk(c, 0x{pc:x}ull, 0x{imm:x});']
        return None
    if bits(i, 31, 22) == 0b1101010100:  # system
        l, op0s, op1, crn, crm, op2, rt_ = (i >> 21 & 1, bits(i, 20, 19), bits(i, 18, 16), bits(i, 15, 12),
                                             bits(i, 11, 8), bits(i, 7, 5), bits(i, 4, 0))
        if op0s == 0 and l == 0 and crn == 0b0010 and rt_ == 31:
            return ['/* hint */']
        if op0s == 0 and l == 0 and crn == 0b0011 and op1 == 3 and rt_ == 31:
            if op2 == 2:
                return ['c.exclusive_addr = ~0ull;']  # CLREX
            if op2 in (4, 5):
                return ['std::atomic_thread_fence(std::memory_order_seq_cst);']  # DSB / DMB
            if op2 == 6:
                return ['/* isb */']
            return None
        if op0s == 1 and l == 0 and crn == 7:  # SYS: cache maintenance (DC/IC) - no effect on host memory
            if op1 == 3 and crm == 4 and op2 == 1:
                return None  # DC ZVA: DCZID_EL0 reports it prohibited, so code should not use it
            return ['/* cache maintenance */']
        if op0s >= 2:
            enc = (op0s << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2
            if l:
                return [w(rt_, 1, f'rt::sysreg_read(c, 0x{pc:x}ull, 0x{enc:x})')]
            return [f'rt::sysreg_write(c, 0x{pc:x}ull, 0x{enc:x}, {r(rt_, 1)});']
        return None
    return None


def cond_expr(i):
    if bits(i, 31, 24) == 0b01010100:
        return f'cond(c.nzcv, {bits(i, 3, 0)})'
    if bits(i, 30, 25) == 0b011010:
        sf, op, rt_ = i >> 31, i >> 24 & 1, bits(i, 4, 0)
        return f'{r(rt_, sf)} {"!=" if op else "=="} 0'
    b = (bits(i, 31, 31) << 5) | bits(i, 23, 19)
    op, rt_ = i >> 24 & 1, bits(i, 4, 0)
    return f'((c.x[{rt_}] >> {b}) & 1) {"!=" if op else "=="} 0' if rt_ != 31 else ('false' if op else 'true')


# ---- loads and stores ----------------------------------------------------------------------------

GP_T = {0: 'uint8_t', 1: 'uint16_t', 2: 'uint32_t', 3: 'uint64_t'}
GP_S = {0: 'int8_t', 1: 'int16_t', 2: 'int32_t', 3: 'int64_t'}


def gp_access(size, opc, rt_, addr):
    """Integer load/store for the 'register' encodings. Returns statement or None."""
    if opc == 0:
        return f'st<{GP_T[size]}>(m, {addr}, {GP_T[size]}({r(rt_, 1)}));'
    if opc == 1:
        return w(rt_, 1, f'ld<{GP_T[size]}>(m, {addr})')
    if size == 3 and opc == 2:
        return '/* prfm */'
    if size == 3 or (size == 2 and opc == 3):
        return None
    if opc == 2:  # sign-extend to 64
        return w(rt_, 1, f'uint64_t(int64_t(ld<{GP_S[size]}>(m, {addr})))')
    return w(rt_, 0, f'uint32_t(int32_t(ld<{GP_S[size]}>(m, {addr})))')  # opc 3: to 32


def fp_access(size, opc, rt_, addr):
    nbytes = 16 if (size == 0 and opc & 2) else 1 << size
    if size != 0 and opc & 2:
        return None
    return f'rt::vld(c, m, {rt_}, {addr}, {nbytes});' if opc & 1 else f'rt::vst(c, m, {rt_}, {addr}, {nbytes});'


def load_store(i, pc):
    if i >> 26 & 1 and bits(i, 29, 24) in (0b001100, 0b001101):  # SIMD structure loads/stores
        return simd.ldst(i)
    rt_, rn = bits(i, 4, 0), bits(i, 9, 5)
    base = r(rn, 1, sp=True)
    v = i >> 26 & 1

    if bits(i, 29, 24) == 0b001000 and not v:  # exclusive / acquire-release
        size, o2, l, o1, rs, o0 = bits(i, 31, 30), i >> 23 & 1, i >> 22 & 1, i >> 21 & 1, bits(i, 20, 16), i >> 15 & 1
        t = GP_T[size]
        if o1:
            return None  # pairs (LDXP/STXP) and CAS: not yet
        if o2 == 0:
            if l:
                return [w(rt_, 1, f'ldx<{t}>(c, m, {base})')]
            return [w(rs, 0, f'stx<{t}>(c, m, {base}, {t}({r(rt_, 1)}))')]
        if o0 == 0:
            return None  # LDLAR/STLLR (v8.1)
        if l:
            return [w(rt_, 1, f'lda<{t}>(m, {base})')]
        return [f'stl<{t}>(m, {base}, {t}({r(rt_, 1)}));']

    if bits(i, 29, 27) == 0b011 and bits(i, 25, 24) == 0:  # load literal
        opc, addr = bits(i, 31, 30), f'0x{pc + sext(bits(i, 23, 5), 19) * 4:x}ull'
        if v:
            if opc == 3:
                return None
            return [f'rt::vld(c, m, {rt_}, {addr}, {4 << opc});']
        if opc == 0:
            return [w(rt_, 0, f'ld<uint32_t>(m, {addr})')]
        if opc == 1:
            return [w(rt_, 1, f'ld<uint64_t>(m, {addr})')]
        if opc == 2:
            return [w(rt_, 1, f'uint64_t(int64_t(ld<int32_t>(m, {addr})))')]
        return ['/* prfm literal */']

    if bits(i, 29, 27) == 0b101:  # load/store pair
        opc, mode, l, rt2 = bits(i, 31, 30), bits(i, 25, 23), i >> 22 & 1, bits(i, 14, 10)
        if mode not in (0b000, 0b001, 0b010, 0b011):
            return None
        if v:
            if opc == 3:
                return None
            size = 4 << opc
        else:
            if opc == 3 or (opc == 1 and not l) or (opc == 1 and mode == 0):
                return None
            size = 8 if opc == 2 else 4
        off = sext(bits(i, 21, 15), 7) * size
        addr = 'ea' if mode != 0b001 else 'eb'
        stmts = [f'const uint64_t eb = {base};', f'const uint64_t ea = eb + {lit(off, 1)};']
        for k, reg in ((0, rt_), (1, rt2)):
            a = f'{addr} + {k * size}'
            if v:
                stmts.append(f'rt::vld(c, m, {reg}, {a}, {size});' if l else f'rt::vst(c, m, {reg}, {a}, {size});')
            elif l:
                if opc == 1:  # LDPSW
                    stmts.append(w(reg, 1, f'uint64_t(int64_t(ld<int32_t>(m, {a})))'))
                else:
                    stmts.append(w(reg, size == 8, f'ld<{GP_T[3 if size == 8 else 2]}>(m, {a})'))
            else:
                stmts.append(f'st<{GP_T[3 if size == 8 else 2]}>(m, {a}, {GP_T[3 if size == 8 else 2]}({r(reg, 1)}));')
        if mode in (0b001, 0b011):  # post / pre index writeback
            stmts.append(w(rn, 1, 'ea', sp=True))
        return ['{ ' + ' '.join(stmts) + ' }']

    if bits(i, 29, 27) == 0b111:  # load/store register
        size, opc = bits(i, 31, 30), bits(i, 23, 22)
        if v:
            scale = 4 if (size == 0 and opc & 2) else size
        else:
            scale = size
        access = (fp_access if v else gp_access)
        if bits(i, 25, 24) == 0b01:  # unsigned immediate
            stmt = access(size, opc, rt_, 'ea')
            if stmt is None:
                return None
            return [f'{{ const uint64_t ea = {base} + {lit(bits(i, 21, 10) << scale, 1)}; {stmt} }}']
        if bits(i, 25, 24) != 0:
            return None
        if not (i >> 21) & 1:
            imm, idx = sext(bits(i, 20, 12), 9), bits(i, 11, 10)
            if idx == 0b10:
                return None  # unprivileged
            stmt = access(size, opc, rt_, 'ea' if idx != 0b01 else 'eb')
            if stmt is None:
                return None
            out = f'{{ const uint64_t eb = {base}; const uint64_t ea = eb + {lit(imm, 1)}; {stmt}'
            if idx in (0b01, 0b11):
                out += ' ' + w(rn, 1, 'ea', sp=True)
            return [out + ' }']
        if bits(i, 11, 10) == 0b10:  # register offset
            rm, option, s = bits(i, 20, 16), bits(i, 15, 13), i >> 12 & 1
            if option not in (2, 3, 6, 7):
                return None
            stmt = access(size, opc, rt_, 'ea')
            if stmt is None:
                return None
            return [f'{{ const uint64_t ea = {base} + extend({r(rm, 1)}, {option}, {scale if s else 0}); {stmt} }}']
        return None  # atomic memory operations (v8.1 LSE)

    return None  # SIMD load/store multiple structures etc.


# ---- data processing, register ------------------------------------------------------------------

def dp_reg(i):
    sf, rd, rn, rm = i >> 31, bits(i, 4, 0), bits(i, 9, 5), bits(i, 20, 16)
    t = T(sf)
    n = 64 if sf else 32
    if bits(i, 28, 24) == 0b01010:  # logical (shifted register)
        opc, shift, nbit, imm6 = bits(i, 30, 29), bits(i, 23, 22), i >> 21 & 1, bits(i, 15, 10)
        if not sf and imm6 > 31:
            return None
        b = shifted(r(rm, sf), sf, shift, imm6)
        if nbit:
            b = f'{t}(~{b})'
        expr = f'{r(rn, sf)} {["&", "|", "^", "&"][opc]} {b}'
        if opc == 3:
            return [f'{{ {t} res = {t}({expr}); c.nzcv = nz<{t}>(res); {w(rd, sf, "res")} }}']
        return [w(rd, sf, expr)]
    if bits(i, 28, 24) == 0b01011:  # add/sub (shifted or extended register)
        sub, setf = i >> 30 & 1, i >> 29 & 1
        if not (i >> 21) & 1:
            shift, imm6 = bits(i, 23, 22), bits(i, 15, 10)
            if shift == 3 or (not sf and imm6 > 31):
                return None
            a, b, dsp = r(rn, sf), shifted(r(rm, sf), sf, shift, imm6), False
        else:
            if bits(i, 23, 22) or bits(i, 12, 10) > 4:
                return None
            option, imm3 = bits(i, 15, 13), bits(i, 12, 10)
            a, b, dsp = r(rn, sf, sp=True), f'{t}(extend({r(rm, 1)}, {option}, {imm3}))', not setf
        if setf:
            bb = f'{t}(~{b})' if sub else b
            return [f'{{ {t} res = adds<{t}>({a}, {bb}, {sub}, c.nzcv); {w(rd, sf, "res")} }}']
        return [w(rd, sf, f'{a} {"-" if sub else "+"} {b}', sp=dsp)]
    if bits(i, 28, 21) == 0b11010000:  # ADC/SBC
        if bits(i, 15, 10):
            return None
        sub, setf = i >> 30 & 1, i >> 29 & 1
        b = f'{t}(~{r(rm, sf)})' if sub else r(rm, sf)
        if setf:
            return [f'{{ {t} res = adds<{t}>({r(rn, sf)}, {b}, carry(c.nzcv), c.nzcv); {w(rd, sf, "res")} }}']
        return [w(rd, sf, f'{r(rn, sf)} + {b} + carry(c.nzcv)')]
    if bits(i, 28, 21) == 0b11010010:  # CCMN/CCMP
        if not (i >> 29) & 1 or (i >> 10) & 1 or (i >> 4) & 1:
            return None
        sub, cc, nzcv = i >> 30 & 1, bits(i, 15, 12), bits(i, 3, 0)
        b = lit(rm, sf) if (i >> 11) & 1 else r(rm, sf)
        bb = f'{t}(~{b})' if sub else b
        return [f'if (cond(c.nzcv, {cc})) (void)adds<{t}>({r(rn, sf)}, {bb}, {sub}, c.nzcv); else c.nzcv = 0x{nzcv << 28:x}u;']
    if bits(i, 28, 21) == 0b11010100:  # conditional select
        if (i >> 29) & 1 or (i >> 11) & 1:
            return None
        op, op2, cc = i >> 30 & 1, bits(i, 11, 10), bits(i, 15, 12)
        b = r(rm, sf)
        alt = [b, f'{t}({b} + 1)', None, None][op2] if not op else [f'{t}(~{b})', f'{t}({t}(0) - {b})', None, None][op2]
        if alt is None:
            return None
        return [w(rd, sf, f'cond(c.nzcv, {cc}) ? {r(rn, sf)} : {alt}')]
    if bits(i, 30, 21) == 0b0011010110:  # data processing (2 source)
        opcode = bits(i, 15, 10)
        a, b = r(rn, sf), r(rm, sf)
        ops = {0b000010: f'udiv<{t}>({a}, {b})', 0b000011: f'sdiv<{t}>({a}, {b})',
               0b001000: f'{a} << ({b} & {n - 1})', 0b001001: f'{a} >> ({b} & {n - 1})',
               0b001010: f'asr<{t}>({a}, {b} & {n - 1})', 0b001011: f'ror<{t}>({a}, {b} & {n - 1})'}
        return [w(rd, sf, ops[opcode])] if opcode in ops else None
    if bits(i, 30, 21) == 0b1011010110:  # data processing (1 source)
        if bits(i, 20, 16):
            return None
        opcode, a = bits(i, 15, 10), r(rn, sf)
        ops = {0b000000: f'rbit<{t}>({a})', 0b000001: f'rev16<{t}>({a})',
               0b000100: f'clz<{t}>({a})', 0b000101: f'cls<{t}>({a})'}
        if opcode == 0b000010:
            ops[opcode] = f'rev32({a})' if sf else f'bswap<uint32_t>({a})'
        if opcode == 0b000011 and sf:
            ops[opcode] = f'bswap<uint64_t>({a})'
        return [w(rd, sf, ops[opcode])] if opcode in ops else None
    if bits(i, 28, 24) == 0b11011:  # data processing (3 source)
        op54, op31, o0, ra = bits(i, 30, 29), bits(i, 23, 21), i >> 15 & 1, bits(i, 14, 10)
        if op54:
            return None
        sign = '-' if o0 else '+'
        if op31 == 0b000:
            return [w(rd, sf, f'{r(ra, sf)} {sign} {r(rn, sf)} * {r(rm, sf)}')]
        if not sf:
            return None
        if op31 in (0b001, 0b101):  # SMADDL/SMSUBL, UMADDL/UMSUBL
            if op31 == 0b001:
                prod = f'uint64_t(int64_t(int32_t({r(rn, 1)})) * int64_t(int32_t({r(rm, 1)})))'
            else:
                prod = f'uint64_t(uint32_t({r(rn, 1)})) * uint64_t(uint32_t({r(rm, 1)}))'
            return [w(rd, 1, f'{r(ra, 1)} {sign} {prod}')]
        if op31 == 0b010 and not o0:
            return [w(rd, 1, f'smulh({r(rn, 1)}, {r(rm, 1)})')]
        if op31 == 0b110 and not o0:
            return [w(rd, 1, f'umulh({r(rn, 1)}, {r(rm, 1)})')]
        return None
    return None


# ---- floating point (scalar) ---------------------------------------------------------------------

def fp_simd(i):
    vec = simd.translate(i)  # Advanced SIMD (vector and scalar forms)
    if vec is not None:
        return vec
    if bits(i, 30, 29) != 0b00 or bits(i, 28, 24) not in (0b11110, 0b11111):
        return None
    ftype = bits(i, 23, 22)
    if (i >> 31) and ftype == 2 and bits(i, 20, 19) == 0b01 and bits(i, 15, 10) == 0 and bits(i, 21, 21):  # FMOV Xd, Vn.D[1] / Vd.D[1], Xn
        opcode, rn_, rd_ = bits(i, 18, 16), bits(i, 9, 5), bits(i, 4, 0)
        if opcode == 0b110:
            return [w(rd_, 1, f'c.v[{rn_}].hi')]
        if opcode == 0b111:
            return [f'c.v[{rd_}].hi = {r(rn_, 1)};']
        return None
    if ftype not in (0, 1):
        return None
    F, get, put = ('float', 'gs', 'ss') if ftype == 0 else ('double', 'gd', 'sd')
    rd, rn, rm = bits(i, 4, 0), bits(i, 9, 5), bits(i, 20, 16)
    sf = i >> 31

    if bits(i, 28, 24) == 0b11111:  # FMADD/FMSUB/FNMADD/FNMSUB
        if sf:
            return None
        o1, o0, ra = i >> 21 & 1, i >> 15 & 1, bits(i, 14, 10)
        a, n, mm = f'{get}(c, {ra})', f'{get}(c, {rn})', f'{get}(c, {rm})'
        expr = [f'fp::muladd({a}, {n}, {mm})', f'fp::muladd({a}, -{n}, {mm})',
                f'fp::muladd(-{a}, -{n}, {mm})', f'fp::muladd(-{a}, {n}, {mm})'][(o1 << 1) | o0]
        return [f'{put}(c, {rd}, {F}({expr}));']

    if not (i >> 21) & 1:  # fixed-point conversions
        if bits(i, 28, 24) != 0b11110:
            return None
        rmode, opcode, scale = bits(i, 20, 19), bits(i, 18, 16), bits(i, 15, 10)
        if not sf and scale < 32:
            return None
        fb = 64 - scale
        it, ut = ('int64_t', 'uint64_t') if sf else ('int32_t', 'uint32_t')
        if rmode == 0 and opcode in (0b010, 0b011):  # SCVTF / UCVTF (fixed-point)
            src = f'{it}({r(rn, sf)})' if opcode == 0b010 else r(rn, sf)
            return [f'{put}(c, {rd}, {F}(std::ldexp({F}({src}), -{fb})));']
        if rmode == 0b11 and opcode in (0b000, 0b001):  # FCVTZS / FCVTZU (fixed-point)
            ty = it if opcode == 0 else ut
            return [w(rd, sf, f'fcvt_int<{ty}>(std::ldexp({get}(c, {rn}), {fb}), 3)')]
        return None
    if bits(i, 15, 10) == 0:  # conversion between FP and integer
        rmode, opcode = bits(i, 20, 19), bits(i, 18, 16)
        it = 'int64_t' if sf else 'int32_t'
        ut = 'uint64_t' if sf else 'uint32_t'
        if opcode in (0b010, 0b011) and rmode == 0:  # SCVTF/UCVTF
            src = f'{it}({r(rn, sf)})' if opcode == 0b010 else r(rn, sf)
            return [f'{put}(c, {rd}, {F}({src}));']
        if opcode in (0b000, 0b001):  # FCVT{N,P,M,Z}{S,U}
            mode = [0, 1, 2, 3][rmode]
            ty = it if opcode == 0 else ut
            return [w(rd, sf, f'fcvt_int<{ty}>({get}(c, {rn}), {mode})')]
        if opcode in (0b100, 0b101) and rmode == 0:  # FCVTA{S,U}
            ty = it if opcode == 0b100 else ut
            return [w(rd, sf, f'fcvt_int<{ty}>({get}(c, {rn}), 4)')]
        if opcode == 0b110 and rmode == 0 and sf == ftype:  # FMOV general <- FP
            return [w(rd, sf, f'c.v[{rn}].lo')]
        if opcode == 0b111 and rmode == 0 and sf == ftype:  # FMOV FP <- general
            return [f'c.v[{rd}] = {{uint64_t({r(rn, sf)}), 0}};']
        return None
    if sf:
        return None
    if bits(i, 14, 10) == 0b10000:  # data processing 1 source
        opcode = bits(i, 20, 15)
        n = f'{get}(c, {rn})'
        simple = {0: n, 1: f'std::fabs({n})', 2: f'-{n}', 3: f'fp::sqrt_({n})',
                  8: f'fround({n}, 0)', 9: f'fround({n}, 1)', 10: f'fround({n}, 2)', 11: f'fround({n}, 3)',
                  12: f'fround({n}, 4)', 14: f'fround({n}, 0)', 15: f'fround({n}, 0)'}
        if opcode in simple:
            return [f'{put}(c, {rd}, {F}({simple[opcode]}));']
        if opcode == 0b000101 and ftype == 0:
            return [f'sd(c, {rd}, double({n}));']
        if opcode == 0b000100 and ftype == 1:
            return [f'ss(c, {rd}, float({n}));']
        return None
    if bits(i, 13, 10) == 0b1000 and bits(i, 15, 14) == 0:  # compare
        opc2 = bits(i, 4, 0)
        if opc2 & 0b00111:
            return None
        b = f'{F}(0)' if opc2 & 0b01000 else f'{get}(c, {rm})'
        return [f'c.nzcv = fcmp<{F}>({get}(c, {rn}), {b});']
    if bits(i, 12, 10) == 0b100:  # FMOV immediate
        if bits(i, 9, 5):
            return None
        pattern = vfp_expand(bits(i, 20, 13), 32 if ftype == 0 else 64)
        return [f'c.v[{rd}] = {{0x{pattern:x}ull, 0}};']
    if bits(i, 11, 10) == 0b10:  # data processing 2 source
        opcode = bits(i, 15, 12)
        a, b = f'{get}(c, {rn})', f'{get}(c, {rm})'
        ops = {0: f'fp::mul({a}, {b})', 1: f'fp::div({a}, {b})', 2: f'fp::add({a}, {b})', 3: f'fp::sub({a}, {b})',
               4: f'fp::max({a}, {b})', 5: f'fp::min({a}, {b})', 6: f'fp::maxnm({a}, {b})', 7: f'fp::minnm({a}, {b})',
               8: f'-fp::mul({a}, {b})'}
        return [f'{put}(c, {rd}, {F}({ops[opcode]}));'] if opcode in ops else None
    if bits(i, 11, 10) == 0b11:  # FCSEL
        cc = bits(i, 15, 12)
        return [f'{put}(c, {rd}, cond(c.nzcv, {cc}) ? {get}(c, {rn}) : {get}(c, {rm}));']
    if bits(i, 11, 10) == 0b01:  # FCCMP/FCCMPE (same flags; E only differs in exception signalling)
        cc, nzcv = bits(i, 15, 12), bits(i, 3, 0)
        return [f'c.nzcv = cond(c.nzcv, {cc}) ? fcmp<{F}>({get}(c, {rn}), {get}(c, {rm})) : 0x{nzcv << 28:x}u;']
    return None

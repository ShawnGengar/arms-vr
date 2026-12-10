"""Differential test of the A64 translator against Unicorn (reference AArch64 emulator).

Usage (repo root, toolchain on PATH):
  python src/tools/recomp/difftest.py extracted/exefs/main.elf build/difftest [--cases 6000] [--seed 1]

Takes the real instructions of the recompiled slice (same selection as recomp.py), skips control flow,
system, exclusive and PC-literal loads, and for each one:
  1. builds a random initial state (X0-X30, SP, NZCV, V0-V31) and a 64 KiB memory window whose bytes
     come from a seeded xorshift (reproduced in C++, so the window is not stored);
  2. runs it in Unicorn; cases that fault there (address outside the window) are dropped;
  3. emits the translated C++ for the rest, compiles a harness with clang++, runs it, and compares
     registers, flags, vector registers and a hash of the window.
Needs: pip install --user unicorn (development only; nothing of it is linked into arms-vr).
"""
import argparse
import os
import random
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a64  # noqa: E402
import recomp  # noqa: E402
from elf import Elf  # noqa: E402

from unicorn import Uc, UcError, UC_ARCH_ARM64, UC_MODE_ARM  # noqa: E402
from unicorn import arm64_const as A  # noqa: E402

WINDOW, WINDOW_SIZE = 0x4000_0000, 0x10000
MASK64 = (1 << 64) - 1


def xorshift_bytes(seed, n):
    s = seed or 0x9E3779B97F4A7C15
    out = bytearray()
    while len(out) < n:
        s ^= (s << 13) & MASK64
        s ^= s >> 7
        s ^= (s << 17) & MASK64
        out += struct.pack('<Q', s)
    return bytes(out[:n])


def fnv1a(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & MASK64
    return h


def testable(i):
    op0 = a64.bits(i, 28, 25)
    if op0 in (0b1010, 0b1011):
        return False  # branches, exceptions, system
    if op0 & 0b0101 == 0b0100:
        if a64.bits(i, 29, 24) == 0b001000:
            return False  # exclusives / acquire-release
        if a64.bits(i, 29, 27) == 0b011 and a64.bits(i, 25, 24) == 0:
            return False  # PC-relative literal loads
    return a64.translate(i, 0, None) is not None


def is_simd(i):
    b = a64.bits
    if b(i, 28, 24) in (0b01110, 0b01111) and not i >> 31:
        return True  # vector data processing
    if b(i, 31, 30) == 0b01 and b(i, 28, 24) in (0b11110, 0b11111):
        return True  # scalar SIMD
    if i >> 26 & 1 and b(i, 29, 24) in (0b001100, 0b001101):
        return True  # structure loads/stores
    if b(i, 30, 29) == 0 and b(i, 28, 24) == 0b11110 and (b(i, 21, 21) == 0 or (i >> 31 and b(i, 23, 22) == 2)):
        return True  # fixed-point conversions, FMOV to/from the upper half
    return False


def is_memory(i):
    return a64.bits(i, 28, 25) & 0b0101 == 0b0100


def random_state(rng, mem):
    if mem:  # every register is a plausible pointer into the window, so any base/index stays near it
        x = [WINDOW + 0x8000 + rng.randrange(-0x400, 0x400) for _ in range(31)]
        sp = WINDOW + 0x8000
    else:
        pool = [0, 1, MASK64, 1 << 63, (1 << 63) - 1, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF]
        x = [rng.choice(pool) if rng.random() < 0.2 else rng.getrandbits(64) for _ in range(31)]
        sp = WINDOW + 0x8000
    nzcv = rng.getrandbits(4) << 28
    v = []
    for _ in range(32):
        if rng.random() < 0.5:
            lo = struct.unpack('<Q', struct.pack('<ff', rng.uniform(-1e3, 1e3), rng.uniform(-1e3, 1e3)))[0]
        else:
            lo = struct.unpack('<Q', struct.pack('<d', rng.uniform(-1e6, 1e6)))[0]
        v.append((lo, rng.getrandbits(64)))
    return x, sp, nzcv, v


def run_unicorn(pc, insn, state, seed):
    x, sp, nzcv, v = state
    uc = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
    page = pc & ~0xFFF
    uc.mem_map(page, 0x1000)
    uc.mem_write(pc, struct.pack('<I', insn))
    uc.mem_map(WINDOW, WINDOW_SIZE)
    uc.mem_write(WINDOW, xorshift_bytes(seed, WINDOW_SIZE))
    uc.reg_write(A.UC_ARM64_REG_CPACR_EL1, 0x300000)  # enable FP/SIMD
    for n in range(29):
        uc.reg_write(A.UC_ARM64_REG_X0 + n, x[n])
    uc.reg_write(A.UC_ARM64_REG_X29, x[29])
    uc.reg_write(A.UC_ARM64_REG_X30, x[30])
    uc.reg_write(A.UC_ARM64_REG_SP, sp)
    uc.reg_write(A.UC_ARM64_REG_NZCV, nzcv)
    for n in range(32):
        uc.reg_write(A.UC_ARM64_REG_Q0 + n, v[n][0] | (v[n][1] << 64))
    uc.emu_start(pc, pc + 4, count=1)
    out_x = [uc.reg_read(A.UC_ARM64_REG_X0 + n) for n in range(29)]
    out_x += [uc.reg_read(A.UC_ARM64_REG_X29), uc.reg_read(A.UC_ARM64_REG_X30)]
    q = [uc.reg_read(A.UC_ARM64_REG_Q0 + n) for n in range(32)]
    return (out_x, uc.reg_read(A.UC_ARM64_REG_SP), uc.reg_read(A.UC_ARM64_REG_NZCV) & 0xF0000000,
            [(a & MASK64, a >> 64) for a in q], fnv1a(uc.mem_read(WINDOW, WINDOW_SIZE)))


HARNESS = r'''
#include <cstdio>
#include <vector>
#include "recomp/rt.h"
using namespace armsvr;
using namespace armsvr::rt;
namespace cases {
%CASES%
}
static GuestFn kCases[] = { %TABLE% };
static std::uint64_t xs(std::uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
int main(int argc, char** argv) {
    std::FILE* in = std::fopen(argv[1], "rb"); std::FILE* out = std::fopen(argv[2], "wb");
    GuestMemory m; m.commit(0x%WINDOW%ull, 0x%SIZE%);
    std::uint32_t n; std::fread(&n, 4, 1, in);
    for (std::uint32_t k = 0; k < n; ++k) {
        std::uint64_t seed, x[31], sp, v[64]; std::uint32_t nzcv;
        std::fread(&seed, 8, 1, in); std::fread(x, 8, 31, in); std::fread(&sp, 8, 1, in);
        std::fread(&nzcv, 4, 1, in); std::fread(v, 8, 64, in);
        std::uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ull;
        for (std::uint64_t o = 0; o < 0x%SIZE%; o += 8) m.write<std::uint64_t>(0x%WINDOW%ull + o, xs(s));
        GuestContext c; for (int i = 0; i < 31; ++i) c.x[i] = x[i]; c.sp = sp; c.nzcv = nzcv;
        for (int i = 0; i < 32; ++i) c.v[i] = {v[2 * i], v[2 * i + 1]};
        kCases[k](c, m);
        std::uint64_t h = 0xCBF29CE484222325ull;
        for (std::uint64_t o = 0; o < 0x%SIZE%; ++o) h = (h ^ *m.host(0x%WINDOW%ull + o)) * 0x100000001B3ull;
        std::fwrite(c.x.data(), 8, 31, out); std::fwrite(&c.sp, 8, 1, out); std::fwrite(&c.nzcv, 4, 1, out);
        for (int i = 0; i < 32; ++i) { std::fwrite(&c.v[i].lo, 8, 1, out); std::fwrite(&c.v[i].hi, 8, 1, out); }
        std::fwrite(&h, 8, 1, out);
    }
    return 0;
}
'''


def float_equal(a, b):
    """Bitwise, but two NaNs in the same lane count as equal (NaN payload propagation differs)."""
    if a == b:
        return True
    da, db = (struct.unpack('<d', struct.pack('<Q', z))[0] for z in (a, b))
    if da != da and db != db:
        return True
    fa, fb = (struct.unpack('<f', struct.pack('<I', z & 0xFFFFFFFF))[0] for z in (a, b))
    return fa != fa and fb != fb and (a >> 32) == (b >> 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('elf')
    ap.add_argument('workdir')
    ap.add_argument('--cases', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--base', type=lambda s: int(s, 0), default=0x08000000)
    ap.add_argument('--address-taken', action='store_true', help='use the full slice (vtable targets as roots)')
    ap.add_argument('--simd', action='store_true', help='test only Advanced SIMD / FP-conversion encodings')
    ap.add_argument('--scalar-fp', action='store_true', help='test only scalar floating-point encodings (1e/1f)')
    ap.add_argument('--only', help='comma-separated hex opcodes to test (all others ignored)')
    ap.add_argument('--tolerate-nan', action='store_true', help='treat NaN-vs-NaN lane differences as equal')
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    os.makedirs(args.workdir, exist_ok=True)

    elf = Elf(args.elf)
    funcs = recomp.discover(elf, args.base)
    exports = elf.exports()
    roots = [args.base + exports['nninitStartup']] + [args.base + a for a in elf.init_array()] + [args.base + exports['nnMain']]
    if args.address_taken:
        roots += sorted(args.base + a for a in elf.address_taken() if args.base + a in funcs)
    chosen = recomp.select(elf, args.base, funcs, roots, 100000 if args.address_taken else 3000)
    distinct = {}
    for f in chosen:
        for pc, i in recomp.insns(elf, args.base, f, funcs[f]):
            if i not in distinct and testable(i) and (not args.simd or is_simd(i)) and (not args.scalar_fp or a64.bits(i, 28, 25) == 0b1111 and a64.bits(i, 31, 30) in (0, 2) and not a64.bits(i, 29, 29)):
                distinct[i] = pc
    rng = random.Random(args.seed)
    if args.only:
        wanted = {int(x, 16) for x in args.only.split(',')}
        distinct = {i: pc for i, pc in distinct.items() if i in wanted}
    picked = list(distinct.items())
    rng.shuffle(picked)
    picked = picked[:args.cases]

    cases, expected, skipped = [], [], 0
    for k, (i, pc) in enumerate(picked):
        seed = rng.getrandbits(64)
        state = random_state(rng, is_memory(i))
        try:
            exp = run_unicorn(pc, i, state, seed)
        except UcError:
            skipped += 1
            continue
        cases.append((i, pc, seed, state))
        expected.append(exp)

    body, table = [], []
    for k, (i, pc, seed, state) in enumerate(cases):
        stmts = a64.translate(i, pc, None)
        body.append(f'void t{k}(GuestContext& c, GuestMemory& m) {{ /* {pc:x} {i:08x} */ {" ".join(stmts)} }}')
        table.append(f'cases::t{k}')
    src = (HARNESS.replace('%CASES%', '\n'.join(body)).replace('%TABLE%', ', '.join(table))
           .replace('%WINDOW%', f'{WINDOW:x}').replace('%SIZE%', f'{WINDOW_SIZE:x}'))
    cpp = os.path.join(args.workdir, 'difftest_cases.cpp')
    open(cpp, 'w', newline='\n').write(src)
    with open(os.path.join(args.workdir, 'in.bin'), 'wb') as f:
        f.write(struct.pack('<I', len(cases)))
        for i, pc, seed, (x, sp, nzcv, v) in cases:
            f.write(struct.pack('<Q', seed) + struct.pack('<31Q', *x) + struct.pack('<QI', sp, nzcv))
            f.write(b''.join(struct.pack('<QQ', lo, hi) for lo, hi in v))

    exe = os.path.join(args.workdir, 'difftest.exe')
    srcs = [cpp] + [os.path.join(root, 'src', p) for p in
                    ('core/guest_memory.cpp', 'runtime/rt.cpp', 'runtime/dispatch.cpp', 'runtime/hle.cpp')]
    subprocess.run(['clang++', '-std=c++20', '-O0', '-w', '-static', '-I', os.path.join(root, 'src'), *srcs, '-o', exe],
                   check=True)
    subprocess.run([exe, os.path.join(args.workdir, 'in.bin'), os.path.join(args.workdir, 'out.bin')], check=True)

    data = open(os.path.join(args.workdir, 'out.bin'), 'rb').read()
    rec = 31 * 8 + 8 + 4 + 32 * 16 + 8
    failures = []
    for k, ((i, pc, seed, state), exp) in enumerate(zip(cases, expected)):
        o = k * rec
        x = list(struct.unpack_from('<31Q', data, o))
        sp, nzcv = struct.unpack_from('<QI', data, o + 248)
        v = [struct.unpack_from('<QQ', data, o + 260 + n * 16) for n in range(32)]
        h, = struct.unpack_from('<Q', data, o + 260 + 512)
        ex, esp, enzcv, ev, eh = exp
        diffs = [f'x{n}: got {x[n]:#x} want {ex[n]:#x}' for n in range(31) if x[n] != ex[n]]
        if sp != esp:
            diffs.append(f'sp: got {sp:#x} want {esp:#x}')
        if nzcv != enzcv:
            diffs.append(f'nzcv: got {nzcv >> 28:04b} want {enzcv >> 28:04b}')
        for n in range(32):
            same = (float_equal(v[n][0], ev[n][0]) and v[n][1] == ev[n][1]) if args.tolerate_nan else v[n] == ev[n]
            if not same:
                diffs.append(f'v{n}: got {v[n][1]:016x}{v[n][0]:016x} want {ev[n][1]:016x}{ev[n][0]:016x}')
        if h != eh:
            diffs.append('memory window differs')
        if args.only:
            rdn = i & 31
            print(f'  case {i:08x}: Vd got {v[rdn][1]:016x}{v[rdn][0]:016x} want {ev[rdn][1]:016x}{ev[rdn][0]:016x}; translation: {a64.translate(i, pc, None)}')
        if diffs:
            failures.append((pc, i, diffs))

    print(f'distinct testable opcodes in slice: {len(distinct)}; run: {len(cases)}; skipped (fault in Unicorn): {skipped}')
    print(f'failures: {len(failures)}')
    for pc, i, diffs in failures[:40]:
        print(f'  {pc:#x} {i:08x}: ' + '; '.join(diffs[:3]))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())

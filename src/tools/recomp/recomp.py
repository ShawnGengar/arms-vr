"""Static recompiler driver: main.elf (AArch64) -> C++20 for src/recomp/generated/.

Usage (from the repo root):
  python -I src/tools/recomp/recomp.py extracted/exefs/main.elf src/recomp/generated [--max-funcs N] [--extra 0xADDR ...]

Steps: function ranges from .eh_frame (+ PLT stubs), roots = nninitStartup, .init_array, nnMain (+ --extra),
breadth-first slice over direct BL/B targets (up to --max-funcs), then one C++ function per guest function.
Calls to functions outside the slice, indirect calls and imports go through rt::call (dispatcher).
Unsupported encodings become rt::unimplemented_insn(pc, opcode).
Addresses in the output are guest addresses (vaddr + --base, default 0x08000000 = runtime/loader.h kMainBase).
"""
import argparse
import bisect
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a64  # noqa: E402
from elf import Elf  # noqa: E402

SHARD_FUNCS = 800  # ~800 functions per file keeps each compile unit around 4 MB


class FuncCtx:
    def __init__(self, start, end, labels, all_labels, known):
        self.start, self.end, self.labels, self.all_labels, self.known = start, end, labels, all_labels, known

    def call(self, target):
        if target in self.known:
            return f'gen::f_{target:x}(c, m);'
        return f'rt::call(c, m, 0x{target:x}ull);'

    def jump(self, target):
        if self.start <= target < self.end and target in self.labels:
            return f'goto L_{target:x};'
        return f'{{ c.pc = 0x{target:x}ull; {self.call(target)} return; }}'  # tail call

    def indirect_jump(self, expr):
        if not self.all_labels:
            return [f'{{ uint64_t tgt = {expr}; rt::call(c, m, tgt); return; }}']
        cases = ' '.join(f'case 0x{a:x}ull: goto L_{a:x};' for a in sorted(self.labels))
        return [f'{{ uint64_t tgt = {expr}; switch (tgt) {{ {cases} default: rt::call(c, m, tgt); return; }} }}']


def discover(elf, base):
    funcs = {base + s: n for s, n in elf.functions_from_eh_frame().items()}
    plt = elf.section('.plt')
    if plt:
        for a in range(plt['addr'] + 32, plt['addr'] + plt['size'], 16):
            funcs.setdefault(base + a, 16)
    return funcs


def insns(elf, base, start, size):
    for pc in range(start, start + size, 4):
        yield pc, elf.u32(pc - base)


def sweep_size(elf, base, start, limit=0x4000):
    """Size of a function without FDE: up to the first unconditional B/BR/RET."""
    for pc in range(start, start + limit, 4):
        i = elf.u32(pc - base)
        if a64.bits(i, 31, 26) == 0b000101 or a64.bits(i, 31, 25) == 0b1101011:
            return pc + 4 - start
    return limit


def extend_over_gap(elf, base, funcs, starts, f):
    """Hand-written assembly sometimes branches into code that no FDE covers (the FDE ends before the function does).
    If a non-call branch of `f` lands between its end and the next function, the function extends to the next one
    (minus trailing zero padding)."""
    nxt = starts[bisect.bisect_right(starts, f)] if bisect.bisect_right(starts, f) < len(starts) else None
    while nxt:
        end = f + funcs[f]
        if not any((bt := a64.branch_target(i, pc)) and bt[0] != 'bl' and end <= bt[1] < nxt
                   for pc, i in insns(elf, base, f, funcs[f])):
            return
        new_end = nxt
        while new_end > end and elf.u32(new_end - 4 - base) == 0:
            new_end -= 4
        if new_end == end:
            return
        funcs[f] = new_end - f


def select(elf, base, funcs, roots, max_funcs):
    chosen, queue = [], collections.deque(roots)
    seen = set()
    starts = sorted(funcs)
    while queue and len(chosen) < max_funcs:
        f = queue.popleft()
        if f in seen:
            continue
        seen.add(f)
        if f not in funcs:
            if not elf.is_exec(f - base):
                continue
            funcs[f] = sweep_size(elf, base, f)
        extend_over_gap(elf, base, funcs, starts, f)
        chosen.append(f)
        for pc, i in insns(elf, base, f, funcs[f]):
            bt = a64.branch_target(i, pc)
            if bt and bt[0] in ('bl', 'b') and not (f <= bt[1] < f + funcs[f]):
                queue.append(bt[1])
    return chosen


def emit_function(elf, base, start, size, known, stats):
    end = start + size
    code = list(insns(elf, base, start, size))
    all_labels = any(a64.is_indirect_jump(i) and a64.bits(i, 24, 21) == 0 and a64.bits(i, 9, 5) != 30
                     for _, i in code)
    labels = {pc for pc, _ in code} if all_labels else set()
    if not all_labels:
        for pc, i in code:
            bt = a64.branch_target(i, pc)
            if bt and bt[0] != 'bl' and start <= bt[1] < end:
                labels.add(bt[1])
    fx = FuncCtx(start, end, labels, all_labels, known)
    out = [f'void f_{start:x}(GuestContext& c, GuestMemory& m) {{  // size 0x{size:x}']
    for pc, i in code:
        if pc in labels:
            out.append(f'L_{pc:x}: c.pc = 0x{pc:x}ull;')
        stmts = a64.translate(i, pc, fx)
        stats['insns'] += 1
        if stmts is None:
            stats['unimplemented'][(i >> 21) & 0x7FF] += 1
            stats['examples'].setdefault((i >> 21) & 0x7FF, (pc, i))
            stmts = [f'rt::unimplemented_insn(c, 0x{pc:x}ull, 0x{i:08x}u);']
        out.append(f'  /* {pc:08x} {i:08x} */ ' + ' '.join(stmts))
    out.append(f'  rt::fell_off(c, 0x{end:x}ull);')
    out.append('}')
    return out


def write_if_changed(path, text):
    if os.path.exists(path) and open(path, encoding='utf-8').read() == text:
        return
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('elf')
    ap.add_argument('outdir')
    ap.add_argument('--base', type=lambda s: int(s, 0), default=0x08000000)
    ap.add_argument('--max-funcs', type=int, default=3000)
    ap.add_argument('--address-taken', action='store_true',
                    help='also use every function pointer stored in data (vtables, callbacks) as a root')
    ap.add_argument('--all-fde', action='store_true',
                    help='every function with an .eh_frame FDE is a root (pointers the address scan cannot see: computed vtables)')
    ap.add_argument('--extra', type=lambda s: int(s, 0), nargs='*', default=[])
    args = ap.parse_args()

    elf = Elf(args.elf)
    base = args.base
    funcs = discover(elf, base)
    exports = elf.exports()
    roots = [base + exports['nninitStartup']] + [base + a for a in elf.init_array()] + [base + exports['nnMain']]
    roots += args.extra
    if args.address_taken:
        roots += sorted(base + a for a in elf.address_taken() if base + a in funcs)
    if args.all_fde:
        roots += sorted(funcs)
    chosen = select(elf, base, funcs, roots, args.max_funcs)
    known = set(chosen)

    os.makedirs(args.outdir, exist_ok=True)
    stats = {'insns': 0, 'unimplemented': collections.Counter(), 'examples': {}}
    header = ['// Generated by src/tools/recomp/recomp.py. Do not edit.', '#pragma once',
              '#include "recomp/recompiled.h"', 'namespace armsvr::gen {']
    header += [f'void f_{f:x}(GuestContext& c, GuestMemory& m);' for f in sorted(chosen)]
    header.append('}  // namespace armsvr::gen')
    write_if_changed(os.path.join(args.outdir, 'functions.h'), '\n'.join(header) + '\n')

    ordered = sorted(chosen)
    shard_names = []
    for s in range(0, len(ordered), SHARD_FUNCS):
        body = ['// Generated by src/tools/recomp/recomp.py from main.elf. Do not edit.',
                '#include "recomp/rt.h"', '#include "recomp/generated/functions.h"',
                'namespace armsvr::gen {', 'using namespace armsvr::rt;']
        for f in ordered[s:s + SHARD_FUNCS]:
            body += emit_function(elf, base, f, funcs[f], known, stats)
        body.append('}  // namespace armsvr::gen')
        name = f'shard_{s // SHARD_FUNCS:03d}.cpp'
        shard_names.append(name)
        write_if_changed(os.path.join(args.outdir, name), '\n'.join(body) + '\n')
    for old in os.listdir(args.outdir):  # drop shards from a previous, larger slice
        if old.startswith('shard_') and old not in shard_names:
            os.remove(os.path.join(args.outdir, old))

    table = ['// Generated by src/tools/recomp/recomp.py. Do not edit.', '#include "recomp/generated/functions.h"',
             'namespace armsvr {', 'namespace {', 'constexpr RecompEntry kTable[] = {']
    table += [f'    {{0x{f:x}ull, gen::f_{f:x}}},' for f in ordered]
    table += ['};', '}  // namespace',
              'std::span<const RecompEntry> recompiled_functions() { return kTable; }', '}  // namespace armsvr']
    write_if_changed(os.path.join(args.outdir, 'recompiled_table.cpp'), '\n'.join(table) + '\n')

    unimpl = sum(stats['unimplemented'].values())
    lines = [f'functions in main.elf (FDE + PLT): {len(funcs)}', f'roots: {len(roots)}',
             f'recompiled functions: {len(chosen)} (limit {args.max_funcs})',
             f'instructions: {stats["insns"]}, unimplemented: {unimpl} ({100.0 * unimpl / max(stats["insns"], 1):.2f}%)',
             '', 'unimplemented encodings by bits[31:21] (count, example pc, opcode):']
    for key, n in stats['unimplemented'].most_common(40):
        pc, i = stats['examples'][key]
        lines.append(f'  {key:03x}  {n:6d}  0x{pc:x}  {i:08x}')
    report = '\n'.join(lines) + '\n'
    write_if_changed(os.path.join(args.outdir, 'report.txt'), report)
    print(report)


if __name__ == '__main__':
    main()

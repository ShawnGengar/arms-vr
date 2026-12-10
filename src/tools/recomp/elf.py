"""Minimal ELF64 (AArch64, little-endian) reader for the recompiler.

Gives: loadable segments, bytes at a virtual address, defined dynamic symbols (exports),
the .init_array slots, and function ranges from .eh_frame (one FDE per function).
Standard library only.
"""
import struct

SHT_DYNSYM, SHT_DYNAMIC, PT_LOAD = 11, 6, 1
DT_INIT_ARRAY, DT_INIT_ARRAYSZ = 25, 27
R_AARCH64_RELATIVE = 1027


class Elf:
    def __init__(self, path):
        self.data = open(path, 'rb').read()
        d = self.data
        if d[:4] != b'\x7fELF' or d[4] != 2 or d[5] != 1:
            raise ValueError('need ELF64 little-endian')
        self.entry, = struct.unpack_from('<Q', d, 0x18)
        phoff, shoff = struct.unpack_from('<QQ', d, 0x20)
        phentsize, phnum, shentsize, shnum, shstrndx = struct.unpack_from('<HHHHH', d, 0x36)
        self.segments = []  # (vaddr, filesz, memsz, offset, flags)
        for i in range(phnum):
            t, fl, off, va, pa, fs, ms, al = struct.unpack_from('<IIQQQQQQ', d, phoff + i * phentsize)
            if t == PT_LOAD:
                self.segments.append((va, fs, ms, off, fl))
        self.sections = []
        for i in range(shnum):
            name, typ, flags, addr, off, size, link, info, align, entsize = struct.unpack_from(
                '<IIQQQQIIQQ', d, shoff + i * shentsize)
            self.sections.append(dict(name_off=name, type=typ, addr=addr, off=off, size=size, link=link))
        strtab = self.sections[shstrndx]
        for s in self.sections:
            start = strtab['off'] + s['name_off']
            s['name'] = d[start:d.index(b'\0', start)].decode()

    def section(self, name):
        return next((s for s in self.sections if s['name'] == name), None)

    def offset_of(self, vaddr, size=1):
        for va, fs, ms, off, fl in self.segments:
            if va <= vaddr and vaddr + size <= va + fs:
                return off + vaddr - va
        raise KeyError(f'vaddr 0x{vaddr:x} not backed by file data')

    def is_exec(self, vaddr):
        return any(va <= vaddr < va + ms and fl & 1 for va, fs, ms, off, fl in self.segments)

    def u32(self, vaddr):
        return struct.unpack_from('<I', self.data, self.offset_of(vaddr, 4))[0]

    def exports(self):
        """Defined dynamic symbols: name -> vaddr."""
        dynsym = next(s for s in self.sections if s['type'] == SHT_DYNSYM)
        strtab = self.sections[dynsym['link']]
        out = {}
        for o in range(dynsym['off'], dynsym['off'] + dynsym['size'], 24):
            name_off, info, other, shndx, value, size = struct.unpack_from('<IBBHQQ', self.data, o)
            if shndx and name_off:
                start = strtab['off'] + name_off
                out[self.data[start:self.data.index(b'\0', start)].decode()] = value
        return out

    def init_array(self):
        """Function vaddrs in .init_array (slots are filled by R_AARCH64_RELATIVE relocations)."""
        dyn = next(s for s in self.sections if s['type'] == SHT_DYNAMIC)
        tags = {}
        for o in range(dyn['off'], dyn['off'] + dyn['size'], 16):
            tag, val = struct.unpack_from('<qQ', self.data, o)
            tags.setdefault(tag, val)
        start, size = tags.get(DT_INIT_ARRAY), tags.get(DT_INIT_ARRAYSZ, 0)
        if start is None:
            return []
        slots = {start + i * 8 for i in range(size // 8)}
        relative = {}
        for s in self.sections:
            if s['name'].startswith('.rela'):
                for o in range(s['off'], s['off'] + s['size'], 24):
                    r_off, r_info, addend = struct.unpack_from('<QQq', self.data, o)
                    if r_info & 0xFFFFFFFF == R_AARCH64_RELATIVE and r_off in slots:
                        relative[r_off] = addend
        return [relative[s] for s in sorted(slots) if s in relative]

    def address_taken(self):
        """Code addresses stored in data: R_AARCH64_RELATIVE addends that point into executable segments."""
        out = set()
        for s in self.sections:
            if s['name'].startswith('.rela'):
                for o in range(s['off'], s['off'] + s['size'], 24):
                    r_off, r_info, addend = struct.unpack_from('<QQq', self.data, o)
                    if r_info & 0xFFFFFFFF == R_AARCH64_RELATIVE and self.is_exec(addend):
                        out.add(addend)
        return out

    def functions_from_eh_frame(self):
        """{start_vaddr: size} from every FDE in .eh_frame."""
        sec = self.section('.eh_frame')
        d, base_off, base_va = self.data, sec['off'], sec['addr']
        cie_enc = {}
        funcs = {}
        pos = 0
        while pos < sec['size']:
            length, = struct.unpack_from('<I', d, base_off + pos)
            if length == 0:
                break
            if length == 0xFFFFFFFF:
                raise ValueError('64-bit DWARF eh_frame not supported')
            rec = pos + 4
            cie_ptr, = struct.unpack_from('<I', d, base_off + rec)
            if cie_ptr == 0:  # CIE: remember its FDE pointer encoding
                cie_enc[pos] = self._cie_fde_encoding(base_off + rec + 4)
            else:
                cie_pos = rec - cie_ptr
                enc = cie_enc.get(cie_pos, 0x1B)
                field = rec + 4
                start = self._read_encoded(base_off + field, base_va + field, enc)
                size = self._read_encoded(base_off + field + self._enc_size(enc), 0, enc & 0x0F)
                if size:
                    funcs[start] = size
            pos = rec + length
        return funcs

    # --- DWARF pointer encodings (only the forms toolchains emit for AArch64) ---
    @staticmethod
    def _enc_size(enc):
        return {0x03: 4, 0x0B: 4, 0x04: 8, 0x0C: 8, 0x00: 8}[enc & 0x0F]

    def _read_encoded(self, off, field_va, enc):
        fmt = {0x03: '<I', 0x0B: '<i', 0x04: '<Q', 0x0C: '<q', 0x00: '<Q'}[enc & 0x0F]
        v, = struct.unpack_from(fmt, self.data, off)
        if enc & 0x70 == 0x10:  # pcrel
            v += field_va
        return v & 0xFFFFFFFFFFFFFFFF

    def _cie_fde_encoding(self, off):
        d = self.data
        version = d[off]
        off += 1
        aug_end = d.index(b'\0', off)
        aug = d[off:aug_end].decode()
        off = aug_end + 1
        _, off = _uleb(d, off)  # code alignment
        _, off = _sleb(d, off)  # data alignment
        if version == 1:
            off += 1  # return address register
        else:
            _, off = _uleb(d, off)
        enc = 0x00
        if aug.startswith('z'):
            _, off = _uleb(d, off)  # augmentation data length
            for ch in aug[1:]:
                if ch == 'R':
                    enc = d[off]
                    off += 1
                elif ch == 'P':
                    penc = d[off]
                    off += 1 + self._enc_size(penc)
                elif ch == 'L':
                    off += 1
        return enc


def _uleb(d, off):
    result = shift = 0
    while True:
        b = d[off]
        off += 1
        result |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return result, off


def _sleb(d, off):
    result = shift = 0
    while True:
        b = d[off]
        off += 1
        result |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            if b & 0x40:
                result -= 1 << shift
            return result, off

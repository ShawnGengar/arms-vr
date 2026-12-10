"""Extracts the RomFS of a patched (BKTR) Switch Program NCA: base NCA + update NCA -> directory.

hactool 1.4.0 returns garbage for every file region that comes from the update (patch) side, so ARMS' romfs
came out wrong (GameConfigSetting.xml, *.szs ... lose their magic). This reads the BKTR tables itself.
Needs pycryptodome (pip install --user pycryptodome). Keys: header_key from prod.keys, and the DECRYPTED
titlekeys (hactool prints them as "Titlekey (Decrypted) (From CLI)").

  python extract_update_romfs.py <prod.keys> <base.nca> <base_titlekey_hex> <update.nca> <update_titlekey_hex> <out dir> [--only substring]

Layout used (LibHac names): NCA3 header = AES-XTS (sectors of 0x200, big-endian sector number); section CTR
counter = 8 bytes section ctr (secure value, generation) + 8 bytes (absolute NCA offset >> 4); in the patch
section the generation word is replaced by the ctr_val of the subsection that contains the offset.
Bucket-tree tables (relocation, subsection) are stored encrypted with the plain section counter.
"""
import bisect
import os
import struct
import sys

from Crypto.Cipher import AES

NODE = 0x4000


def xts_decrypt(key32, data, sector0=0, sector_size=0x200):
    k1, k2 = AES.new(key32[:16], AES.MODE_ECB), AES.new(key32[16:], AES.MODE_ECB)
    out = bytearray()
    for s in range(len(data) // sector_size):
        t = int.from_bytes(k2.encrypt((sector0 + s).to_bytes(16, 'big')), 'little')
        for b in range(sector_size // 16):
            blk = data[s * sector_size + b * 16:s * sector_size + b * 16 + 16]
            x = (int.from_bytes(blk, 'little') ^ t).to_bytes(16, 'little')
            out += (int.from_bytes(k1.decrypt(x), 'little') ^ t).to_bytes(16, 'little')
            t <<= 1
            if t >> 128:
                t = (t & ((1 << 128) - 1)) ^ 0x87
    return bytes(out)


class Nca:
    def __init__(self, path, header_key, titlekey):
        self.f = open(path, 'rb')
        self.key = titlekey
        hdr = xts_decrypt(header_key, self.f.read(0xC00))
        assert hdr[0x200:0x204] == b'NCA3', 'header decryption failed (wrong header_key?)'
        self.hdr = hdr
        self.sections = []
        for i in range(4):
            start, end = struct.unpack_from('<II', hdr, 0x240 + i * 0x10)
            fs = hdr[0x400 + i * 0x200:0x400 + (i + 1) * 0x200]
            self.sections.append((start * 0x200, end * 0x200, fs))

    def ctr_read(self, abs_off, size, ctr8):
        """AES-CTR read of `size` bytes at absolute NCA offset `abs_off` with the 8-byte counter prefix."""
        a = abs_off & ~15
        self.f.seek(a)
        raw = self.f.read(size + (abs_off - a))
        iv = ctr8 + (a >> 4).to_bytes(8, 'big')
        return AES.new(self.key, AES.MODE_CTR, initial_value=iv, nonce=b'').decrypt(raw)[abs_off - a:]

    def section_ctr8(self, i):  # stored little-endian in the FS header at 0x140; used big-endian
        return self.sections[i][2][0x140:0x148][::-1]


class Storage:
    """A byte-addressable view: .read(offset, size)."""

    def read(self, off, size):
        raise NotImplementedError


class BaseRomfs(Storage):
    def __init__(self, nca):
        self.nca, (self.start, self.end, _) = nca, nca.sections[1]
        self.ctr8 = nca.section_ctr8(1)

    def read(self, off, size):
        return self.nca.ctr_read(self.start + off, size, self.ctr8)


def parse_bucket_tree(blob, entry_size):
    """Entries of a bucket-tree table: [(raw entry bytes)], plus the end offset stored in the first node."""
    end_offset = struct.unpack_from('<q', blob, 8)[0]
    n_sets = struct.unpack_from('<i', blob, 4)[0]
    entries = []
    for s in range(n_sets):
        base = NODE * (1 + s)
        _, count, _ = struct.unpack_from('<iiq', blob, base)
        for e in range(count):
            o = base + 0x10 + e * entry_size
            entries.append(blob[o:o + entry_size])
    return entries, end_offset


class PatchedRomfs(Storage):
    def __init__(self, base_nca, upd):
        self.base, self.upd = BaseRomfs(base_nca), upd
        start, end, fs = upd.sections[1]
        self.start = start
        assert fs[4] == 4, 'update section 1 is not BKTR-encrypted'
        reloc_off, reloc_size = struct.unpack_from('<QQ', fs, 0x100)
        sub_off, sub_size = struct.unpack_from('<QQ', fs, 0x120)
        self.ctr8 = upd.section_ctr8(1)
        secure = self.ctr8[:4]
        reloc = upd.ctr_read(start + reloc_off, reloc_size, self.ctr8)
        sub = upd.ctr_read(start + sub_off, sub_size, self.ctr8)
        magic_r = fs[0x110:0x114], fs[0x130:0x134]
        assert magic_r == (b'BKTR', b'BKTR'), f'BKTR headers not found: {magic_r}'
        rel_entries, self.virtual_size = parse_bucket_tree(reloc, 0x14)
        sub_entries, self.patch_size = parse_bucket_tree(sub, 0x10)
        want = struct.unpack_from('<I', fs, 0x118)[0], struct.unpack_from('<I', fs, 0x138)[0]
        assert (len(rel_entries), len(sub_entries)) == want, f'table entry counts {len(rel_entries), len(sub_entries)} != header {want}'
        self.reloc = [struct.unpack_from('<QQi', e) for e in rel_entries]  # (virtual, physical, storage)
        self.reloc_keys = [r[0] for r in self.reloc]
        self.sub = [struct.unpack_from('<QII', e) for e in sub_entries]  # (offset, _, ctr_val)
        self.sub_keys = [s[0] for s in self.sub]
        self.secure = secure
        print(f'BKTR: {len(self.reloc)} relocation entries, {len(self.sub)} subsections, '
              f'virtual size 0x{self.virtual_size:x}', file=sys.stderr)

    def read_patch(self, off, size):
        out = bytearray()
        while size > 0:
            i = bisect.bisect_right(self.sub_keys, off) - 1
            nxt = self.sub_keys[i + 1] if i + 1 < len(self.sub_keys) else self.patch_size
            n = min(size, nxt - off)
            ctr8 = self.secure + struct.pack('>I', self.sub[i][2])
            out += self.upd.ctr_read(self.start + off, n, ctr8)
            off, size = off + n, size - n
        return bytes(out)

    def read(self, off, size):
        out = bytearray()
        while size > 0:
            i = bisect.bisect_right(self.reloc_keys, off) - 1
            v, p, storage = self.reloc[i]
            nxt = self.reloc_keys[i + 1] if i + 1 < len(self.reloc) else self.virtual_size
            n = min(size, nxt - off)
            phys = p + (off - v)
            out += self.base.read(phys, n) if storage == 0 else self.read_patch(phys, n)
            off, size = off + n, size - n
        return bytes(out)


def walk_romfs(st, ivfc_data_offset):
    hdr = st.read(ivfc_data_offset, 0x50)
    (hsize, dh_o, dh_s, dm_o, dm_s, fh_o, fh_s, fm_o, fm_s, data_o) = struct.unpack('<10Q', hdr)
    assert hsize == 0x50, f'romfs header not found at 0x{ivfc_data_offset:x} (size field {hsize:#x})'
    dirs, files = st.read(ivfc_data_offset + dm_o, dm_s), st.read(ivfc_data_offset + fm_o, fm_s)

    def dir_path(o):
        parts = []
        while o != 0xFFFFFFFF:
            parent, _, _, _, _, nlen = struct.unpack_from('<6I', dirs, o)
            name = dirs[o + 0x18:o + 0x18 + nlen].decode('utf-8')
            if nlen:
                parts.append(name)
            o = parent if parent != o else 0xFFFFFFFF
        return '/'.join(reversed(parts))

    pos = 0
    while pos < len(files):
        parent, _, off, size, _, nlen = struct.unpack_from('<IIQQII', files, pos)
        name = files[pos + 0x20:pos + 0x20 + nlen].decode('utf-8')
        yield (dir_path(parent) + '/' + name).lstrip('/'), ivfc_data_offset + data_o + off, size
        pos += (0x20 + nlen + 3) & ~3


def main():
    keys, base_nca, base_tk, upd_nca, upd_tk, out = sys.argv[1:7]
    only = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None
    header_key = next(bytes.fromhex(l.split('=')[1].strip()) for l in open(keys) if l.startswith('header_key'))
    base = Nca(base_nca, header_key, bytes.fromhex(base_tk))
    upd = Nca(upd_nca, header_key, bytes.fromhex(upd_tk))
    st = PatchedRomfs(base, upd)
    # IVFC level 5 (the RomFS itself): its data offset is in the hash data of the update FS header.
    fs = upd.sections[1][2]
    levels = [struct.unpack_from('<QQI', fs, 0x8 + 0x8 + 0x8 + i * 0x18) for i in range(6)]
    ivfc_data = levels[5][0]
    print(f'IVFC level5 data offset 0x{ivfc_data:x}', file=sys.stderr)
    n = 0
    for path, off, size in walk_romfs(st, ivfc_data):
        if only and only not in path:
            continue
        dst = os.path.join(out, path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, 'wb') as f:
            done = 0
            while done < size:
                chunk = min(size - done, 8 << 20)
                f.write(st.read(off + done, chunk))
                done += chunk
        n += 1
    print(f'{n} files written to {out}', file=sys.stderr)


if __name__ == '__main__':
    main()

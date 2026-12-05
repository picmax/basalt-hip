"""Build a probe pack: my UD-Q4 pack's everything, but the `experts` section + experts.layout taken
byte-for-byte from the MX8 pack (20 NVFP4 layers + 4 MXFP8). One variable: the expert encoding.

Run with ~/src/basalt-probe/.venv/bin/python.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

MAGIC = b"BASALTMF"
VERSION = 2
SECTION_ALIGN = 2 << 20
HEADER = 64
ENTRY = 128

MINE = Path("/home/max/src/basalt-probe/models/Inkling-2-Mini-NVFP4-MX8-DFlash2.basalt")   # base: MX8 container
MX8 = Path("/home/max/src/basalt-probe/models/Inkling-2-Mini-UD-Q4_K_XL.basalt")          # experts come from mine
OUT = Path("/home/max/src/basalt-probe/models/Inkling-2-Mini-MX8-container-my-experts.basalt")
SWAP = {"experts", "experts.layout"}


def table(path):
    with open(path, "rb") as f:
        head = f.read(HEADER)
        magic, version, n, total, _ = struct.unpack("<8sIIQ40s", head)
        assert magic == MAGIC, f"{path}: not a pack"
        out = {}
        for _ in range(n):
            name, off, size, digest, _pad = struct.unpack("<64sQQ32s16s", f.read(ENTRY))
            out[name.rstrip(b"\0").decode()] = (off, size, digest)
        return out


def read(path, off, size):
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(size)


mine = table(MINE)
mx8 = table(MX8)
assert SWAP <= set(mx8), "MX8 has no experts section"

if OUT.exists():
    OUT.unlink()
entries = []
with open(OUT, "wb") as out:
    out.write(b"\0" * SECTION_ALIGN)       # header table lives here; rewritten at the end (it carries file_bytes)
    for name in sorted(mine, key=lambda n: (n not in SWAP, n)):
        src, (off, size, _) = (MX8, mx8[name]) if name in SWAP else (MINE, mine[name])
        blob = read(src, off, size)
        pad = (-out.tell()) % SECTION_ALIGN
        out.write(b"\0" * pad)
        at = out.tell()
        out.write(blob)
        entries.append((name, at, size, hashlib.sha256(blob).digest()))
    end = out.tell()
    out.seek(0)
    out.write(struct.pack("<8sIIQ40s", MAGIC, VERSION, len(entries), end, b"\0" * 40))
    for name, at, size, digest in entries:
        out.write(struct.pack("<64sQQ32s16s", name.encode(), at, size, digest, b"\0" * 16))

print(f"wrote {OUT} ({OUT.stat().st_size:,} B), {len(entries)} sections")
for name in sorted(SWAP):
    print(f"  {name:16s} from MX8: {mx8[name][1]:,} B")

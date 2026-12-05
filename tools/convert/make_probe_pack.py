"""Probe: my UD-Q4 pack with the non-expert differences stripped, one at a time.

mode "clean": drop the empty `dense`/`dense.index`/`hc8` sections and the 24 `attn_sink.weight`
alias entries the converter added, and relabel the transposed rel-bias tensors F32 (as the engine's
own pack does). Everything the model computes stays identical.

Usage: make_probe_pack.py clean out.basalt
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

MAGIC, VERSION, SECTION_ALIGN, HEADER, ENTRY = b"BASALTMF", 2, 2 << 20, 64, 128
SRC = Path("/home/max/src/basalt-probe/models/Inkling-2-Mini-UD-Q4_K_XL.basalt")
DROP = {"dense", "dense.index", "hc8"}

mode, out_path = sys.argv[1], Path(sys.argv[2])


def table(path):
    with open(path, "rb") as f:
        magic, version, n, total, _ = struct.unpack("<8sIIQ40s", f.read(HEADER))
        assert magic == MAGIC
        secs = {}
        for _ in range(n):
            name, off, size, digest, _pad = struct.unpack("<64sQQ32s16s", f.read(ENTRY))
            secs[name.rstrip(b"\0").decode()] = (off, size)
        return secs


def read(path, off, size):
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(size)


secs = table(SRC)
meta = json.loads(read(SRC, *secs["meta"]))

removed = []
if mode == "softcap":
    mx = table(Path("/home/max/src/basalt-probe/models/Inkling-2-Mini-NVFP4-MX8-DFlash2.basalt"))
    mx_kv = json.loads(read("/home/max/src/basalt-probe/models/Inkling-2-Mini-NVFP4-MX8-DFlash2.basalt", *mx["meta"]))["gguf_kv"]
    added = {}
    for k in ("inkling2.expert_gate_softcap", "inkling2.expert_up_softcap"):
        if k in mx_kv and k not in meta["gguf_kv"]:
            meta["gguf_kv"][k] = mx_kv[k]; added[k] = mx_kv[k]
    print("added keys:", added)
elif mode in ("clean", "meta"):
    for name in list(secs):
        if name in DROP:
            secs.pop(name); removed.append(name)
    # attn_sink.weight is required by the engine and my pack only has it as an alias: keep it
    aliases = [n for n in meta["tensors"] if n.endswith(".attn_sink.weight")]
    print(f"aliases kept: {len(aliases)}")
    for n, t in meta["tensors"].items():
        if t.get("type") == "F32T":
            t["type"] = "F32"
    meta.pop("sections_from", None)
    if mode == "meta":   # the records the engine's own pack carries and a converted pack does not
        mx = table(Path("/home/max/src/basalt-probe/models/Inkling-2-Mini-NVFP4-MX8-DFlash2.basalt"))
        mx_meta = json.loads(read("/home/max/src/basalt-probe/models/Inkling-2-Mini-NVFP4-MX8-DFlash2.basalt", *mx["meta"]))
        for k in ("hf_config", "checkpoint"):
            if k in mx_meta:
                meta[k] = mx_meta[k]
        print("copied meta keys:", [k for k in ("hf_config", "checkpoint") if k in mx_meta])
    print(f"aliases removed: {len(aliases)}; sections dropped: {removed}")
else:
    raise SystemExit("unknown mode")

meta["tensors"] = {k: meta["tensors"][k] for k in sorted(meta["tensors"])}
meta = json.dumps(meta, indent=1).encode()

if out_path.exists():
    out_path.unlink()
entries = []
with open(out_path, "wb") as out:
    out.write(b"\0" * SECTION_ALIGN)
    for name, (off, size) in sorted(secs.items()):
        blob = meta if name == "meta" else read(SRC, off, size)
        out.write(b"\0" * ((-out.tell()) % SECTION_ALIGN))
        at = out.tell(); out.write(blob)
        entries.append((name, at, len(blob), hashlib.sha256(blob).digest()))
    end = out.tell()
    out.seek(0)
    out.write(struct.pack("<8sIIQ40s", MAGIC, VERSION, len(entries), end, b"\0" * 40))
    for name, at, size, digest in entries:
        out.write(struct.pack("<64sQQ32s16s", name.encode(), at, size, digest, b"\0" * 16))

print(f"wrote {out_path} ({out_path.stat().st_size:,} B), {len(entries)} sections")

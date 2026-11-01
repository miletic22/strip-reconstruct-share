"""Build the data release archives (owner only): one `<set>.tar.zst`, split into ≤ 2 GB parts,
plus SHA256SUMS, for each set in tools/data_sets.json. Sets are built one at a time.

    python tools/build_data_release.py <out_dir> [set ...] [--src <checkout with the data>]   # default: every set
    gh release create data-v1 -R miletic22/strip-reconstruct-share --title "Data v1" \
        --notes-file <out_dir>/NOTES.md <out_dir>/*.part* <out_dir>/SHA256SUMS

A set flagged "dereference" is archived with its symlinks followed. The archives hold
paths relative to the repo root, so tools/fetch_data.py unpacks them in place.
Needs zstd. Standard library only."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "tools/data_sets.json").read_text())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def build(name: str, out: Path, src: Path):
    s = CFG["sets"][name]
    missing = [p for p in s["paths"] if not (src / p).exists()]
    if missing:
        sys.exit(f"{name}: missing {missing}")
    if list(out.glob(f"{name}.tar.zst.part*")):
        print(f"{name}: parts exist in {out}, skipped"); return
    tar = ["tar", "-cf", "-"] + (["-h"] if s.get("dereference") else []) + ["-C", str(src), *s["paths"]]
    t = subprocess.Popen(tar, stdout=subprocess.PIPE)
    z = subprocess.Popen(["zstd", "-T4", "-6", "-q", "-c"], stdin=t.stdout, stdout=subprocess.PIPE)
    subprocess.run(["split", "-b", CFG["part_size"], "-a", "2", "-d", "-", str(out / f"{name}.tar.zst.part")],
                   stdin=z.stdout, check=True)
    if t.wait() or z.wait():
        sys.exit(f"{name}: archiving failed")
    parts = sorted(out.glob(f"{name}.tar.zst.part*"))
    print(f"{name}: {len(parts)} part(s), {sum(p.stat().st_size for p in parts) / 1e9:.2f} GB", flush=True)


def main():
    args, src = sys.argv[1:], ROOT
    if "--src" in args:
        i = args.index("--src"); src = Path(args[i + 1]).resolve(); del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    out = Path(args[0]).resolve(); out.mkdir(parents=True, exist_ok=True)
    names = args[1:] or list(CFG["sets"])
    unknown = [n for n in names if n not in CFG["sets"]]
    if unknown:
        sys.exit(f"unknown set(s) {unknown}")
    for n in names:
        build(n, out, src)
    parts = sorted(out.glob("*.tar.zst.part*"))
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in parts))
    print(f"SHA256SUMS: {len(parts)} parts")


if __name__ == "__main__":
    main()

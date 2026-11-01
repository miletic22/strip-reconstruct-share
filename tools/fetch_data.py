"""Download generated data sets from the GitHub release, verify them and unpack them in place.

    python tools/fetch_data.py --list                  # sets, sizes on disk, which are present
    python tools/fetch_data.py stage2_frozen_test      # one or more sets
    python tools/fetch_data.py --model 2               # every set of one model
    python tools/fetch_data.py --all
    Priority 1: test and dev sets behind every reported number; 2: training sets;
    3: training caches (large, about 27 GB).

Each set is `<set>.tar.zst`, split into `<set>.tar.zst.partNN` (≤ 2 GB) in release
`data-v1` (tools/data_sets.json). Every part is checked against the release's SHA256SUMS
before anything is unpacked; the archive unpacks to the paths in data_sets.json, relative to
the repo root. Needs: `gh` (logged in, with access to the repo) and `zstd`.
Standard library only. Run from anywhere; paths resolve from the repo root."""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "tools/data_sets.json").read_text())
CACHE = ROOT / ".cache/data_release"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def need(tool: str):
    if not shutil.which(tool):
        sys.exit(f"{tool} not found: install it (macOS: brew install {tool}; Ubuntu: apt install {tool})")


def gh_download(patterns: list[str], dest: Path):
    cmd = ["gh", "release", "download", CFG["release"], "-R", CFG["repo"], "-D", str(dest), "--clobber"]
    for p in patterns:
        cmd += ["-p", p]
    subprocess.run(cmd, check=True)


def fetch(name: str, keep: bool):
    s = CFG["sets"][name]
    for dep in s.get("needs", []):              # sets this one is built from
        fetch(dep, keep)
    if all((ROOT / p).exists() for p in s["paths"]):
        print(f"{name}: already present, skipped (delete {s['paths']} to fetch again)")
        return
    d = CACHE / name
    d.mkdir(parents=True, exist_ok=True)
    gh_download([f"{name}.tar.zst.part*", "SHA256SUMS"], d)
    sums = dict(l.split()[::-1] for l in (d / "SHA256SUMS").read_text().splitlines() if l.strip())
    parts = sorted(d.glob(f"{name}.tar.zst.part*"))
    expected = sorted(k for k in sums if k.startswith(f"{name}.tar.zst.part"))
    if [p.name for p in parts] != expected:
        sys.exit(f"{name}: parts on disk {[p.name for p in parts]} != release list {expected}")
    for p in parts:
        if sha256(p) != sums[p.name]:
            sys.exit(f"{name}: checksum mismatch in {p.name}; delete {d} and try again")
    print(f"{name}: {len(parts)} part(s) verified, unpacking")
    cat = subprocess.Popen(["cat", *map(str, parts)], stdout=subprocess.PIPE)
    z = subprocess.Popen(["zstd", "-dc"], stdin=cat.stdout, stdout=subprocess.PIPE)
    subprocess.run(["tar", "-xf", "-", "-C", str(ROOT)], stdin=z.stdout, check=True)
    if cat.wait() or z.wait():
        sys.exit(f"{name}: decompression failed")
    if not keep:
        shutil.rmtree(d)
    if s.get("rebuild"):                        # e.g. links into other sets, made on this machine
        print(f"{name}: {s['rebuild']}")
        subprocess.run(shlex.split(s["rebuild"]), cwd=ROOT, check=True)
    print(f"{name}: done -> {', '.join(s['paths'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", type=int, choices=[1, 2])
    ap.add_argument("--keep", action="store_true", help="keep the downloaded parts in .cache/")
    a = ap.parse_args()
    if a.list or not (a.sets or a.all or a.model):
        for n, s in CFG["sets"].items():
            here = "present" if all((ROOT / p).exists() for p in s["paths"]) else "-"
            print(f"{n:24s} model {s['model']}  priority {s.get('priority', '-')}  {here:8s} {s['role']}")
        return
    names = list(CFG["sets"]) if a.all else [n for n, s in CFG["sets"].items() if s["model"] == a.model] if a.model else a.sets
    unknown = [n for n in names if n not in CFG["sets"]]
    if unknown:
        sys.exit(f"unknown set(s) {unknown}; see --list")
    need("gh"); need("zstd")
    for n in names:
        fetch(n, a.keep)


if __name__ == "__main__":
    main()

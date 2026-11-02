"""Check weight files against models/SHA256SUMS before loading them.

A pickle (joblib, or torch.load with weights_only=False) runs code while it loads, so a
swapped checkpoint could run anything. Every file under models/ is listed in
models/SHA256SUMS (sha256sum format, paths from the repo root); a file is loaded only if
its hash matches its line. A file that is not listed, or does not match, raises WeightsError.

Checkpoints you trained yourself (runs/...) are not listed. To load them during development
set STRIP_ALLOW_UNVERIFIED_WEIGHTS=1; torch checkpoints are still loaded with
weights_only=True, joblib files have no such guard.

    sha256(path)          hex digest of a file
    record(path)          {"path", "sha256"}, for a solution's provenance
    verified(path)        path, after checking it against SHA256SUMS
    torch_load(path)      torch.load(verified(path), weights_only=True)
    joblib_load(path)     joblib.load(verified(path))

    uv run python tools/weights_sums.py           # check models/ against SHA256SUMS
    uv run python tools/weights_sums.py --write   # rewrite SHA256SUMS after adding weights
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMS = ROOT / "models" / "SHA256SUMS"
OPT_OUT = "STRIP_ALLOW_UNVERIFIED_WEIGHTS"


class WeightsError(RuntimeError):
    pass


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(path: str | Path) -> dict:
    return {"path": str(path), "sha256": sha256(path)}


def read_sums(sums: Path = SUMS) -> dict[Path, str]:
    """{resolved path: digest}; paths in the file are relative to the folder above models/."""
    out = {}
    for line in (sums.read_text().splitlines() if sums.exists() else []):
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[(sums.parent.parent / name.lstrip("*")).resolve()] = digest
    return out


def verified(path: str | Path, sums: Path = SUMS) -> Path:
    path = Path(path)
    want = read_sums(sums).get(path.resolve())
    if want is None:
        if os.environ.get(OPT_OUT) == "1":
            return path
        raise WeightsError(f"{path} is not listed in {sums}. Only listed weights are loaded; "
                           f"set {OPT_OUT}=1 to load your own checkpoint during development.")
    got = sha256(path)
    if got != want:
        raise WeightsError(f"{path} does not match {sums}: sha256 {got}, expected {want}. "
                           "The file has changed since it was listed; do not load it.")
    return path


def torch_load(path: str | Path, map_location="cpu"):
    import torch
    # Shipped checkpoints hold only tensors and plain dicts/lists/str/numbers.
    return torch.load(verified(path), map_location=map_location, weights_only=True)


def joblib_load(path: str | Path):
    import joblib
    # joblib is a pickle and cannot be loaded safely; the checksum is the only protection.
    return joblib.load(verified(path))

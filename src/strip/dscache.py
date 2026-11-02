"""Per-dataset cache files that cannot be mistaken for another dataset's.

A cache named after the dataset folder alone gives two piles in folders of the same name
(caseA/pile, caseB/pile) one file, and when the piece ids are generic (s0001, ...) nothing
downstream notices. Here the file name carries a hash of the dataset's absolute path and its
manifest bytes, and a loaded cache must list the manifest's piece ids in manifest order.
Files are written through a temporary file and renamed, so a killed run leaves no partial file."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def dataset_key(ds) -> str:
    """16 hex digits of sha256(absolute dataset path, NUL, manifest.json bytes)."""
    ds = Path(ds).resolve()
    h = hashlib.sha256(str(ds).encode())
    h.update(b"\0")
    h.update((ds / "manifest.json").read_bytes())
    return h.hexdigest()[:16]


def cache_file(cache_dir, ds, suffix: str = ".npz") -> Path:
    """<cache_dir>/<folder name>_<dataset_key><suffix>; the folder name is only for people."""
    return Path(cache_dir) / f"{Path(ds).resolve().name}_{dataset_key(ds)}{suffix}"


def manifest_ids(ds) -> list[str]:
    return [str(e["id"]) for e in json.loads((Path(ds) / "manifest.json").read_text())["pieces"]]


def check_ids(ids, ds, cache) -> None:
    """Raise if a cache's piece ids are not the dataset's manifest ids, in order."""
    got, want = [str(x) for x in ids], manifest_ids(ds)
    if got != want:
        raise ValueError(f"cache {cache} does not belong to dataset {ds}: {len(got)} cached ids, "
                         f"{len(want)} in the manifest, first difference at "
                         f"{next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))}")


def write_atomic(path, data: bytes | str) -> None:
    """Write to a temporary file next to path, then rename it over path: a killed run leaves
    either the old file or the new one, never part of one."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with open(tmp, "wb") as fh:
        fh.write(data.encode() if isinstance(data, str) else data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def savez_atomic(path, **arrays) -> None:
    """np.savez(path, **arrays) through a temporary file (see write_atomic)."""
    import numpy as np
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)

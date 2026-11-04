"""Per-strip page signatures for page grouping: the ink profile along the strip.

On a vertically shredded page every strip is cut across the same text lines,
so strips of one page have ink at the same positions along their length
(line pitch, paragraph gaps, letterhead), adjacent or not. The signature is the
column-wise ink sum (along the strip), high-passed and downsampled, plus tint.
usage: page_signatures.py <dataset_dir> [...]   -> runs/global_solve/sig_<name>.npz"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from strip.contract import load_manifest
from strip.pieces import load_dataset

BIN = 8          # px per signature bin (300 dpi: ~0.7 mm)


def light(p):
    """What signature(), bins() and the blank test need of a strip, without its image: the
    column-wise ink sum (1 x length), the strip's extent and its dark-pixel share. For
    load_dataset(then=light), so a large pile never holds every strip's image at once."""
    return SimpleNamespace(id=p.id, ink_any=p.ink_any.sum(axis=0, keepdims=True),
                           ink=np.empty((0, p.ink.shape[1]), bool), height=p.height,
                           dark=float((p.ink_any > 0.5).mean()))


def bins(p):
    """The signature's own length in bins (the rest of the padded vector is padding)."""
    return -(-p.ink.shape[1] // BIN)


def signature(p, length):
    prof = p.ink_any.sum(axis=0).astype(np.float64)               # along the strip
    prof = np.convolve(prof, np.ones(BIN) / BIN, mode="same")[::BIN]
    out = np.zeros(length)
    out[:min(length, prof.size)] = prof[:length]
    out -= np.convolve(out, np.ones(31) / 31, mode="same")    # keep line structure only
    return out / (np.linalg.norm(out) + 1e-9)


def main():
    for ds in sys.argv[1:]:
        ds = Path(ds)
        pieces = load_dataset(ds, load_manifest(ds), workers=4)
        length = max(p.ink.shape[1] for p in pieces) // BIN + 1
        S = np.stack([signature(p, length) for p in pieces]).astype(np.float32)
        tint = np.stack([np.asarray(p.tint, float)[:3] for p in pieces])
        width = np.array([p.height for p in pieces])
        orient = np.array([p.orient_score for p in pieces])      # >0 looks upright (pieces.py)
        np.savez_compressed(f"runs/global_solve/sig_{ds.name}.npz", ids=np.array([p.id for p in pieces]),
                            S=S, tint=tint, width=width, orient=orient)
        print(ds.name, S.shape, flush=True)


if __name__ == "__main__":
    main()

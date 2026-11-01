"""Page-level cues for strips of a page fed sideways (cuts along the text lines).

The ink profile along such a strip is word positions in one line, which no other strip
shares, so page_signatures.signature does not group these pages. What strips of one page
do share:
  tilt     the angle of the text against the cut (tan). All cuts on a page are parallel
           and the text was laid out straight, so every strip of a page shows the page's
           feed skew. The ink is straightened against the strip's own edge midline (the
           strip may bow), cut into 64 px segments along the strip, and the row profiles of
           segments 1-4 apart are cross-correlated on interior rows only (a horizontal
           window that cuts the ink would pull the angle to zero); the slope is the
           least-squares fit of offset against distance. The same under a 180-degree turn.
           On 20 dev2 pages: robust sd within a page 0.0031, sd of page medians 0.0057.
  toner    median darkness of the dark ink pixels.
  ink      share of dark pixels.
Paper tint is not used: in the simulator each strip is scanned with its own lighting, so
its spread within a page exceeds the spread between pages.
usage: sideways_signatures.py <dataset_dir> [...]   -> runs/global_solve/sidesig_<name>.npz"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from strip.contract import load_manifest
from strip.pieces import load_dataset

SEG, DMAX, MARGIN, MIN_CORR, MAX_TAN = 64, 4, 10, 0.6, 0.03
FEATS = ["tilt", "tilt_weight", "toner", "ink"]


def straightened(p) -> np.ndarray:
    ink = p.ink.astype(np.float64)
    mid = (p.top + p.bottom) / 2
    sh = np.round(mid - np.median(mid)).astype(int)
    out = np.empty_like(ink)
    for c in range(ink.shape[1]):
        out[:, c] = np.roll(ink[:, c], -sh[c])
    return out


def tilt(st: np.ndarray) -> tuple[float, float]:
    """(tan of the text angle against the cut, weight = sum of squared distances used)."""
    h, W = st.shape
    n = W // SEG
    P = st[:, :n * SEG].reshape(h, n, SEG).sum(2).T
    num = den = 0.0
    for d in range(1, DMAX + 1):
        lim = int(np.ceil(MAX_TAN * d * SEG)) + 1
        if h - 2 * MARGIN - 2 * lim < 15:
            continue
        for k in range(n - d):
            a, b = P[k], P[k + d]
            if a[MARGIN:h - MARGIN].sum() < 20 or b[MARGIN:h - MARGIN].sum() < 20:
                continue
            A = a[MARGIN + lim:h - MARGIN - lim]
            A = A - A.mean()
            cs = []
            for s in range(-lim, lim + 1):
                B = b[MARGIN + lim + s:h - MARGIN - lim + s]
                B = B - B.mean()
                cs.append((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-9))
            cs = np.array(cs)
            j = int(cs.argmax())
            if cs[j] < MIN_CORR or j == 0 or j == len(cs) - 1:
                continue
            off = j - lim + 0.5 * (cs[j - 1] - cs[j + 1]) / (cs[j - 1] - 2 * cs[j] + cs[j + 1])
            num += off * d * SEG
            den += (d * SEG) ** 2
    return (num / den, den) if den > 0 else (np.nan, 0.0)


def features(p) -> np.ndarray:
    out = np.full(len(FEATS), np.nan)
    dark = p.ink[p.ink > 0.5]
    out[3] = (p.ink > 0.5).mean()
    if dark.size < 200:
        return out
    out[0], out[1] = tilt(straightened(p))
    out[2] = np.median(dark)
    return out


def compute(ds: Path, workers: int = 8):
    pieces = load_dataset(ds, load_manifest(ds), workers=workers)
    with ProcessPoolExecutor(workers) as ex:
        F = np.stack(list(ex.map(features, pieces, chunksize=32)))
    return [p.id for p in pieces], F


def main():
    for ds in sys.argv[1:]:
        ds = Path(ds)
        ids, F = compute(ds)
        out = Path("runs/global_solve") / f"sidesig_{ds.name}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, ids=np.array(ids), F=F, feats=np.array(FEATS))
        print(ds.name, F.shape, "->", out, flush=True)


if __name__ == "__main__":
    main()

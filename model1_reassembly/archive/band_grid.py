"""Grid over edge-band depth/size/high-pass: argmax accuracy of the true lower neighbour."""
import sys
from pathlib import Path
import numpy as np
import strip.features as fe
from strip.contract import GroundTruth, load_manifest
from strip.pieces import load_dataset

def profile(v, side, width, skip, rows, hp):
    band = v.edge_band(side, rows, skip=skip)
    prof = band.mean(axis=0)
    prof = np.clip(prof - np.median(prof) - 0.05, 0, None)
    prof[:fe.END_COLS] = prof[-fe.END_COLS:] = 0
    if hp:
        prof = prof - fe._box(prof, hp)
    out = np.zeros(width, np.float32); out[:prof.size] = prof
    return out

if __name__ == "__main__":
    ds = Path(sys.argv[1])
    gt = GroundTruth.load(ds / "ground_truth.json")
    views = fe.make_views(load_dataset(ds, load_manifest(ds), 12))[0::2]
    idx = {v.id: k for k, v in enumerate(views)}
    width = max(v.width for v in views)
    pairs = [(idx[a], idx[b]) for p in gt.pages.values() for a, b in zip([x for x in p.strip_ids if x], [x for x in p.strip_ids if x][1:])]
    for skip in [0, 2, 4, 8]:
        for rows in [2, 4, 8]:
            line = f"skip={skip} rows={rows}:"
            for hp in [0, 15, 41]:
                bot = np.stack([profile(v, "bottom", width, skip, rows, hp) for v in views])
                top = np.stack([profile(v, "top", width, skip, rows, hp) for v in views])
                best, _ = fe._best_cosine(fe._unit(bot), fe._unit(top)); np.fill_diagonal(best, -9)
                am = np.argmax(best, axis=1)
                line += f"  hp{hp}={np.mean([am[i] == j for i, j in pairs]):.3f}"
            print(line, flush=True)

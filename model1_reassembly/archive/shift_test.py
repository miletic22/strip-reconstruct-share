import sys
from pathlib import Path
import numpy as np
import strip.features as fe
from strip.contract import GroundTruth, load_manifest
from strip.pieces import load_dataset

if __name__ == "__main__":
    ds = Path(sys.argv[1])
    gt = GroundTruth.load(ds / "ground_truth.json")
    views = fe.make_views(load_dataset(ds, load_manifest(ds), 12))[0::2]   # upright only
    idx = {v.id: k for k, v in enumerate(views)}
    width = max(v.width for v in views)
    pairs = [(idx[a], idx[b]) for p in gt.pages.values() for a, b in zip([x for x in p.strip_ids if x], [x for x in p.strip_ids if x][1:])]
    for name, fn in [("fine", fe._band_profile), ("words", fe._word_profile)]:
        bot = np.stack([fn(v, "bottom", width) for v in views]); top = np.stack([fn(v, "top", width) for v in views])
        for ms in [4, 12, 30, 60]:
            fe.MAX_SHIFT = ms
            best, shift = fe._best_cosine(fe._unit(bot), fe._unit(top)); np.fill_diagonal(best, -9)
            am = np.argmax(best, axis=1)
            acc = np.mean([am[i] == j for i, j in pairs])
            sh = [shift[i, j] for i, j in pairs]
            print(f"{name:<6} max_shift={ms:<3} argmax acc={acc:.3f}  true-pair |shift| median={np.median(sh):.0f} p90={np.percentile(sh, 90):.0f}")

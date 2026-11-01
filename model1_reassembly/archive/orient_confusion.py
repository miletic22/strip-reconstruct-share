import sys
import numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.pieces import load_dataset

if __name__ == "__main__":
    ds = sys.argv[1]
    ps = load_dataset(ds, load_manifest(ds))
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    t = np.array([gt.pieces[p.id].flipped for p in ps]); pr = np.array([p.flipped for p in ps])
    s = np.array([p.orient_score for p in ps])
    print("truth flipped:", t.sum(), " predicted flipped:", pr.sum(), " caught:", (t & pr).sum(), " false flips:", (~t & pr).sum())
    # raw score sign relative to truth (score is reported after our flip, so recover raw)
    raw = np.where(pr, -s, s)
    for name, sel in [("upright", ~t), ("flipped", t)]:
        print(name, "raw score quantiles:", np.round(np.quantile(raw[sel], [0.1, 0.25, 0.5, 0.75, 0.9]), 3))

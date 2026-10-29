"""Row-level top-1 of the true successor on a flip set, split by the kind of the
cut between the two strips (text / sparse / blank, from cuts.json).
usage: top1_by_cut.py <dataset_dir> <compat.npz> [...]"""
import json, sys
from collections import Counter
import numpy as np
from strip.contract import GroundTruth
from strip.evaluate import true_pairs
from strip.shredder import cut_kind

ds = sys.argv[1]
gt = GroundTruth.load(f"{ds}/ground_truth.json")
cuts = json.load(open(f"{ds}/cuts.json"))
for path in sys.argv[2:]:
    z = np.load(path)
    ids = [str(x) for x in z["ids"]]
    pos = {p: k for k, p in enumerate(ids)}
    L = np.array(z["L"], np.float64)
    m = len(L)
    np.fill_diagonal(L, -np.inf)
    k = np.arange(m)
    L[k, k ^ 1] = -np.inf
    best = L.argmax(1)
    up = lambda p: 2 * pos[p] + int(gt.pieces[p].flipped)
    tot, hit = Counter(), Counter()
    for (a, b), kind in true_pairs(gt).items():
        if a not in pos or b not in pos:
            continue
        ink = cuts.get(a, {}).get("bottom_ink")
        c = "gap" if kind == "gap" else cut_kind(ink) if ink is not None else "?"
        for t in (c, "all"):
            tot[t] += 1
            hit[t] += best[up(a)] == up(b)
    print(path, json.dumps({t: (tot[t], round(hit[t] / tot[t], 4)) for t in sorted(tot)}))

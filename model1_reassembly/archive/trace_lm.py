"""Where do true between-lines joins get lost? candidates -> LM applied -> LM ranks them first."""
import sys
from pathlib import Path
import joblib, numpy as np
from strip.contract import GroundTruth
from strip.features import join_labels
from strip.lm import LineScorer
from strip.pipeline import prepare, solve
from strip.rerank import NAMES2

if __name__ == "__main__":
    ds, model = Path(sys.argv[1]), sys.argv[2]
    gt = GroundTruth.load(ds / "ground_truth.json")
    sc = LineScorer()
    prep = prepare(ds, 12, False, sc)
    tr = {}
    solve(prep, joblib.load(model), sc, 0.1, tr)
    views = prep.views
    y = join_labels(views, gt)
    # orientation classifier accuracy
    ok = [ (views[2*k].orient_score < 0) == gt.pieces[views[2*k].id].flipped for k in range(len(views)//2)]
    print(f"orientation classifier accuracy: {np.mean(ok):.3f}")
    cand = {tuple(c): k for k, c in enumerate(tr["cand"])}
    stats = {}
    for i, j in zip(*np.nonzero(y)):
        a, b = gt.pieces[views[i].id], gt.pieces[views[j].id]
        up = a if a.strip_index < b.strip_index else b
        if (views[i].orient_score < 0) or (views[j].orient_score < 0):
            continue   # only count the readable-orientation copy of each join
        kind = up.bottom_edge
        s = stats.setdefault(kind, [0, 0, 0, 0])
        s[0] += 1
        k = cand.get((i, j))
        if k is None: continue
        s[1] += 1
        if tr["X2"][k, NAMES2.index("lm_has")]:
            s[2] += 1
            row = [kk for (ii, jj), kk in cand.items() if ii == i and tr["X2"][kk, NAMES2.index("lm_has")]]
            best = max(row, key=lambda kk: tr["X2"][kk, NAMES2.index("lm_pmi")])
            s[3] += best == k
    for kind, (n, c, l, top) in sorted(stats.items()):
        print(f"{kind:<14} true joins {n:>4}  in candidates {c/n:.2f}  LM applied {l/n:.2f}  LM ranks it first {top/max(l,1):.2f}")

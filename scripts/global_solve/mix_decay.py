"""Neighbour accuracy as more pages are mixed (D3): greedy vs TSP vs Sinkhorn."""
import json, sys
import numpy as np
from strip.contract import GroundTruth, Solution
from strip.evaluate import evaluate
from strip.global_solve import Compat, Settings, global_solve, synthetic_compat, NEG

def restrict(gt, pages):
    keep = {pid: gt.pages[pid] for pid in pages}
    pieces = {p: t for p, t in gt.pieces.items() if t.page_id in keep}
    return GroundTruth(gt.version, pieces, keep, [])

sources = {}
z = np.load(sys.argv[1] if len(sys.argv) > 1 else "runs/global_solve/compat_hand_s_cdip.npz")
gt = GroundTruth.load("data/s_cdip/ground_truth.json")
sources["hand"] = ([str(x) for x in z["ids"]], z["L"], gt)
sizes = [sum(s is not None for s in p.strip_ids) for p in gt.pages.values()]
ids_s, C_s, gt_s, _ = synthetic_compat(sizes, 0.85, seed=5)
sources["synth85"] = (ids_s, C_s.dense, gt_s)
rows = []
for src, (ids, L, g) in sources.items():
    pos = {p: k for k, p in enumerate(ids)}
    pages = sorted(g.pages)
    rng = np.random.default_rng(0)
    for n_pages in [1, 5, 20, 50, 100]:
        reps = 5 if n_pages < 50 else (2 if n_pages < 100 else 1)
        acc = {m: [] for m in ["greedy", "tsp", "sinkhorn"]}
        for r in range(reps):
            sel = list(rng.choice(pages, n_pages, replace=False))
            gs = restrict(g, sel)
            sub_ids = [p for p in ids if p in gs.pieces]
            idx = np.array([pos[p] for p in sub_ids])
            Ls = L[np.ix_(idx, idx)]
            for m in acc:
                sol = global_solve(sub_ids, Ls, False, Settings(method=m, break_logodds=NEG, time_limit=30),
                                   mixed=True)
                acc[m].append(evaluate(gs, sol)["neighbor_accuracy"])
        for m, a in acc.items():
            row = dict(source=src, pages=n_pages, method=m, nb=float(np.mean(a)), reps=reps)
            rows.append(row)
            print(json.dumps(row), flush=True)
json.dump(rows, open("runs/global_solve/mix_decay.json", "w"), indent=1)

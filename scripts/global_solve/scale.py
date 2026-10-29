"""Runtime and accuracy at scale on sparse top-20 synthetic compat (pages of 42 strips)."""
import json, time, sys
import numpy as np
from strip.evaluate import evaluate
from strip.global_solve import Settings, global_solve, synthetic_compat, compat_top1, NEG

FLIPS_ONLY = "--flips-only" in sys.argv     # re-run only the flipped rows, keep the others
CASES = [(240, 0.0), (600, 0.0), (1200, 0.0), (240, 0.5), (1200, 0.5)]
rows = []
if FLIPS_ONLY:
    rows = [r for r in json.load(open("runs/global_solve/scale.json")) if r["flips"] == 0]
    CASES = [c for c in CASES if c[1] > 0]
for n_pages, flip in CASES:
    t = time.time()
    ids, C, gt, orient = synthetic_compat([42] * n_pages, 0.9, seed=n_pages, topk=20, flip_prob=flip)
    gen = time.time() - t
    for name, kw in [("greedy", dict(method="greedy")), ("sinkhorn", dict(method="sinkhorn")),
                     ("tsp-fragments", dict(method="tsp", strategy="single")),
                     ("tsp-cluster", dict(method="tsp", strategy="cluster", max_cluster=1000))]:
        tm = {}
        t = time.time()
        try:
            sol = global_solve(ids, C, flip > 0, Settings(break_logodds=NEG, time_limit=20 if flip else 60, **kw),
                               orient=orient, timing=tm)
        except Exception as e:
            print(n_pages * 42, flip, name, "ERROR", e, flush=True)
            continue
        sec = time.time() - t
        ev = evaluate(gt, sol)
        row = dict(n=n_pages * 42, flips=flip, solver=name, seconds=sec, nb=ev["neighbor_accuracy"],
                   lit=ev["literature_accuracy"], flip_acc=ev["flip_accuracy"],
                   timing={k: (round(v, 2) if isinstance(v, float) else v) for k, v in tm.items()})
        rows.append(row)
        print(json.dumps(row), flush=True)
        json.dump(rows, open("runs/global_solve/scale.json", "w"), indent=1)

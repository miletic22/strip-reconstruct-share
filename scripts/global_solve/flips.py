"""Unknown orientation (D2-sized, half the pieces upside down): GTSP vs greedy vs Sinkhorn."""
import json, time
import numpy as np
from strip.contract import GroundTruth
from strip.benchmark import page_instances
from strip.evaluate import evaluate
from strip.global_solve import Settings, global_solve, synthetic_compat, compat_top1, NEG
sizes = [len(t) for t in page_instances(GroundTruth.load("data/s_isri_ocr/ground_truth.json")).values()]
rows = []
for p in [0.8, 0.9, 0.95]:
    for ostr in [0.0, 0.5, 1.5]:
        ids, C, gt, orient = synthetic_compat(sizes, p, tail="binormal", seed=7, flip_prob=0.5, orient_strength=ostr)
        for m in ["greedy", "tsp", "sinkhorn"]:
            t = time.time()
            ev = evaluate(gt, global_solve(ids, C, True, Settings(method=m, break_logodds=NEG, time_limit=30, sinkhorn_with_flips=True), orient=orient))
            row = dict(p=p, top1=compat_top1(C, gt, ids), orient_strength=ostr, method=m, strict_nb=ev["strict_neighbor_acc"],
                       nb=ev["neighbor_accuracy"], flip=ev["flip_accuracy"], s=time.time() - t)
            rows.append(row); print(json.dumps(row), flush=True)
json.dump(rows, open("runs/global_solve/flips.json", "w"), indent=1)

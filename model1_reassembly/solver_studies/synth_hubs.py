"""D2-sized mixed instances: calibrated binormal scores and per-strip bias (hubs)."""
import json
import numpy as np
from strip.contract import GroundTruth
from strip.evaluate import evaluate
from strip.global_solve import Settings, global_solve, single_page_eval, synthetic_compat, compat_top1, NEG

gt0 = GroundTruth.load("data/s_isri_ocr/ground_truth.json")
pages = [sum(s is not None for s in p.strip_ids) for p in gt0.pages.values()]
rows = []
for tail, hub in [("binormal", 0.0), ("binormal", 1.0), ("geometric", 1.0)]:
    for p in [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]:
        ids, C, gt, _ = synthetic_compat(pages, p, tail=tail, seed=int(p * 1000), hub_sd=hub)
        top1 = compat_top1(C, gt, ids)
        for m in ["greedy", "tsp", "sinkhorn"]:
            ev = evaluate(gt, global_solve(ids, C, False, Settings(method=m, break_logodds=NEG, time_limit=10)))
            sp = single_page_eval(gt, ids, C, Settings(method=m, time_limit=1))
            row = dict(tail=tail, hub=hub, p=p, top1=top1, method=m, nb=ev["neighbor_accuracy"],
                       lit=ev["literature_accuracy"], sp=sp["mean"])
            rows.append(row)
            print(json.dumps(row), flush=True)
json.dump(rows, open("runs/global_solve/synth_hubs.json", "w"), indent=1)

"""End-to-end accuracy vs compatibility top-1 on D2/D3-sized synthetic instances."""
import json, sys, time
import numpy as np
from strip.contract import GroundTruth
from strip.evaluate import evaluate
from strip.global_solve import Settings, global_solve, single_page_eval, synthetic_compat, compat_top1, NEG

def sizes(name):
    gt = GroundTruth.load(f"data/{name}/ground_truth.json")
    return [sum(s is not None for s in p.strip_ids) for p in gt.pages.values()
            if sum(s is not None for s in p.strip_ids) >= 2]

PS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]
rows = []
for ds in ["s_isri_ocr", "s_cdip"]:
    pages = sizes(ds)
    for tail in ["geometric", "uniform"]:
        for p in PS:
            ids, C, gt, _ = synthetic_compat(pages, p, tail=tail, seed=int(p * 1000))
            top1 = compat_top1(C, gt, ids)
            for m in ["greedy", "tsp", "sinkhorn"]:
                t = time.time()
                sol = global_solve(ids, C, False, Settings(method=m, break_logodds=NEG, time_limit=30))
                ev = evaluate(gt, sol)
                mixed_s = time.time() - t
                sp = single_page_eval(gt, ids, C, Settings(method=m, time_limit=2))
                row = dict(ds=ds, tail=tail, p=p, top1=top1, method=m, nb=ev["neighbor_accuracy"],
                           lit=ev["literature_accuracy"], sp=sp["mean"], sp_sd=sp["sd"],
                           mixed_s=mixed_s, sp_s=sp["seconds"])
                rows.append(row)
                print(json.dumps(row), flush=True)
            json.dump(rows, open("runs/global_solve/synth_study.json", "w"), indent=1)

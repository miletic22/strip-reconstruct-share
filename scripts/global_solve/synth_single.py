"""Single-page protocol: each page its own instance, p = within-page top-1."""
import json
import numpy as np
from strip.contract import GroundTruth
from strip.global_solve import Settings, single_page_eval, synthetic_compat, compat_top1

def sizes(name):
    gt = GroundTruth.load(f"data/{name}/ground_truth.json")
    return [sum(s is not None for s in p.strip_ids) for p in gt.pages.values()
            if sum(s is not None for s in p.strip_ids) >= 2]

rows = []
for ds in ["s_isri_ocr", "s_cdip"]:
    pages = sizes(ds)
    for tail in ["geometric", "uniform"]:
        for p in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]:
            acc = {m: [] for m in ["greedy", "tsp", "sinkhorn"]}
            t1 = []
            for k, size in enumerate(pages):
                ids, C, gt, _ = synthetic_compat([size], p, tail=tail, seed=k + int(p * 1e4))
                t1.append(compat_top1(C, gt, ids))
                for m in acc:
                    acc[m].append(single_page_eval(gt, ids, C, Settings(method=m, time_limit=1))["mean"])
            for m, a in acc.items():
                row = dict(ds=ds, tail=tail, p=p, top1=float(np.mean(t1)), method=m,
                           sp=float(np.mean(a)), sp_sd=float(np.std(a)))
                rows.append(row)
                print(json.dumps(row), flush=True)
json.dump(rows, open("runs/global_solve/synth_single.json", "w"), indent=1)

"""compat source x solver on D1-D3: single-page mean ± sd, mixed literature/neighbor accuracy,
review curve. usage: bench_real.py <tag> <compat_pattern with {name}> [datasets...]"""
import json, sys, time
from pathlib import Path
import numpy as np
from strip.contract import GroundTruth
from strip.evaluate import evaluate, true_pairs
from strip.global_solve import Compat, Settings, global_solve, single_page_eval, compat_top1, NEG

tag, pattern, CUT = sys.argv[1], sys.argv[2], float(sys.argv[3])
names = sys.argv[4:] or ["s_marques", "s_isri_ocr", "s_cdip"]
SOLVERS = [("greedy", dict(method="greedy")), ("tsp", dict(method="tsp", strategy="single")),
           ("tsp-cluster", dict(method="tsp", strategy="cluster", max_cluster=300)),
           ("sinkhorn", dict(method="sinkhorn"))]

def review_curve(sol, pairs, n_true, fracs=(0, .05, .1, .25, .5)):
    j = sorted(sol.joins, key=lambda x: x[2])
    ok = np.array([(a, b) in pairs for a, b, _ in j])
    out = {}
    for f in fracs:
        m = int(round(f * len(j)))
        out[f] = (ok.sum() + (~ok[:m]).sum()) / n_true
    return out

res = {}
for name in names:
    z = np.load(pattern.format(name=name))
    ids, L = [str(x) for x in z["ids"]], z["L"]
    gt = GroundTruth.load(f"data/{name}/ground_truth.json" if Path(f"data/{name}").exists() else f"runs/deep/{name}/ground_truth.json")
    C = Compat.from_dense(L)
    pairs = true_pairs(gt)
    r = {"top1": compat_top1(C, gt, ids)}
    for sname, kw in SOLVERS:
        row = {}
        if sname != "tsp-cluster":
            sp = single_page_eval(gt, ids, C, Settings(time_limit=2, **kw))
            row.update(sp_mean=sp["mean"], sp_sd=sp["sd"], sp_perfect=sp["perfect_pages"], sp_s=sp["seconds"])
        for brk_name, brk in [("nocut", NEG), ("cut0", CUT)]:
            for conf in ["sinkhorn", "margin"]:
                if brk_name == "cut0" and conf == "margin":
                    continue
                t = time.time()
                timing = {}
                sol = global_solve(ids, C, False, Settings(break_logodds=brk, confidence=conf, time_limit=60, **kw), timing=timing)
                sec = time.time() - t
                ev = evaluate(gt, sol)
                key = f"{brk_name}"
                if conf == "sinkhorn":
                    row[key] = dict(lit=ev["literature_accuracy"], nb=ev["neighbor_accuracy"], prec=ev["join_precision"],
                                    chains=len(sol.chains), s=sec, calib=ev.get("join_calibration"))
                if brk_name == "nocut":
                    row[f"review_{conf}"] = review_curve(sol, pairs, len(pairs))
        res_line = f"{name:11s} {sname:12s} " + (f"sp {row['sp_mean']:.3f}±{row['sp_sd']:.3f} " if 'sp_mean' in row else " " * 18) + \
            f"lit {row['nocut']['lit']:.3f} nb {row['nocut']['nb']:.3f} ({row['nocut']['s']:.1f}s) | cut0 nb {row['cut0']['nb']:.3f} prec {row['cut0']['prec']:.3f} chains {row['cut0']['chains']}" + \
            f" | review25 sk {row['review_sinkhorn'][.25]:.3f} mg {row['review_margin'][.25]:.3f}"
        print(res_line, flush=True)
        r[sname] = row
    res[name] = r
    print(name, "top1", r["top1"], flush=True)
json.dump(res, open(f"runs/global_solve/bench_{tag}.json", "w"), indent=1, default=str)

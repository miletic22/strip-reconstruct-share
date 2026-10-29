"""MCMC posterior temperature: ECE/Brier of join marginals on D2 and D3 for several T
(pick T on one set, read the other). Page order from LKH, as in page_posterior."""
import json
import numpy as np
from strip.benchmark import page_instances
from strip.contract import GroundTruth
from strip.global_solve import mcmc_marginals, tsp_paths

def run(name, T, max_pages=40):
    z = np.load(f"runs/global_solve/compat_hand_{name}.npz")
    ids = [str(x) for x in z["ids"]]; L = z["L"]; pos = {p: k for k, p in enumerate(ids)}
    gt = GroundTruth.load(f"data/{name}/ground_truth.json")
    conf, ok = [], []
    for k, (pid, truth) in enumerate(list(page_instances(gt).items())[:max_pages]):
        nodes = np.array([pos[p] for p in truth])
        sub = L[np.ix_(nodes, nodes)]
        order = tsp_paths(sub, time_limit=1)[0]
        rng = np.random.default_rng(k)
        post = mcmc_marginals(sub, [order, order, list(rng.permutation(order))], steps=20000, temperature=T, seed=k)
        conf += [post["marginals"][a, b] for a, b in zip(order, order[1:])]
        ok += [b == a + 1 for a, b in zip(order, order[1:])]
    conf, ok = np.array(conf), np.array(ok, float)
    edges = np.linspace(0, 1, 6); ece = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf >= lo) & ((conf < hi) | (hi == 1))
        if s.any(): ece += s.mean() * abs(conf[s].mean() - ok[s].mean())
    return dict(name=name, T=T, ece=float(ece), brier=float(((conf - ok) ** 2).mean()), mean_conf=float(conf.mean()), acc=float(ok.mean()))

rows = []
for name in ["s_isri_ocr", "s_cdip"]:
    for T in [1.0, 0.7, 0.5, 0.35]:
        r = run(name, T); rows.append(r); print(json.dumps(r), flush=True)
json.dump(rows, open("runs/global_solve/temp_sweep.json", "w"), indent=1)

"""Calibration of per-join confidences on a compat source (default: the learned
runs/compat/{name}.npz), under docs/evaluation_protocol.md: the MCMC posterior
temperature is chosen on D3 (development) and applied unchanged to D1 and D2
(test). Per page: TSP order, MCMC join marginals, Sinkhorn and margin
confidences. Reports ECE / Brier / AUC, reliability bins, the review budget
(share of joins checked, lowest confidence first) needed to reach 99% and
99.9% join precision, and per-page entropy flags.
usage: posterior_learned.py [pattern] [tag]"""
import json, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score
from strip.benchmark import page_instances
from strip.contract import GroundTruth
from strip.global_solve import Compat, join_confidence, mcmc_marginals, tsp_paths

_pos = [a for a in sys.argv[1:sys.argv.index("--add")] ] if "--add" in sys.argv else sys.argv[1:]
PATTERN = _pos[0] if len(_pos) > 0 else "runs/compat/{name}.npz"
TAG = _pos[1] if len(_pos) > 1 else "learned"
TEMPS = [0.5, 0.35, 0.25, 0.18, 0.12]   # a first grid (2.0 ... 0.5) on D3 gave ECE 0.73 ... 0.18, still falling
import os
if os.environ.get("TEMPS_OVERRIDE"):
    TEMPS = [float(x) for x in os.environ["TEMPS_OVERRIDE"].split(",")]

def pages(name):
    z = np.load(PATTERN.format(name=name))
    ids = [str(x) for x in z["ids"]]; L = z["L"]; pos = {p: k for k, p in enumerate(ids)}
    from pathlib import Path
    gt = GroundTruth.load(f"data/{name}/ground_truth.json" if Path(f"data/{name}").exists()
                          else f"runs/deep/{name}/ground_truth.json")
    for k, (pid, truth) in enumerate(page_instances(gt).items()):
        rank = np.random.default_rng(k).permutation(len(truth))   # shuffled local indices
        nodes = np.array([pos[truth[r]] for r in rank])
        sub = L[np.ix_(nodes, nodes)]
        order = tsp_paths(sub, time_limit=1)[0]
        yield pid, sub, order, [rank[b] == rank[a] + 1 for a, b in zip(order, order[1:])]

def ece(conf, ok, bins=10):
    conf, ok = np.asarray(conf), np.asarray(ok, float); e = 0.0; out = []
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf >= lo) & ((conf < hi) | (hi == 1))
        if s.any():
            e += s.mean() * abs(conf[s].mean() - ok[s].mean())
            out.append(dict(bin=f"{lo:.1f}-{hi:.1f}", n=int(s.sum()), conf=float(conf[s].mean()), acc=float(ok[s].mean())))
    return float(e), out

def budget(conf, ok, target):
    o = np.argsort(conf); okk = np.asarray(ok)[o]; n = len(okk)
    wrong_cum = np.r_[0, np.cumsum(~okk)]
    prec = (okk.sum() + wrong_cum) / n
    r = int(np.argmax(prec >= target)) if (prec >= target).any() else n
    return r / n

def run(name, temps, steps=20000):
    rec = {T: [] for T in temps}; sk, mg, oks, pg = [], [], [], []
    t0 = time.time()
    for k, (pid, sub, order, ok) in enumerate(pages(name)):
        rng = np.random.default_rng(k)
        inits = [order, order, list(rng.permutation(order))]
        C = Compat.from_dense(sub)
        joins = np.array(list(zip(order, order[1:])))
        for T in temps:
            post = mcmc_marginals(sub, inits, steps=steps, temperature=T, seed=k)
            m = [float(post["marginals"][a, b]) for a, b in joins]
            rec[T] += m
            if T == temps[0]:
                pg.append(dict(page=pid, acc=float(np.mean(ok)), map_mass=float(post["init_mass"][0]),
                               entropy=post["entropy_bound"], rhat=post["rhat"]))
        sk += join_confidence(C, joins, "sinkhorn", C.floor, k=len(order) - 1).tolist()
        mg += join_confidence(C, joins, "margin", C.floor, k=len(order) - 1).tolist()
        oks += ok
    oks = np.array(oks)
    res = dict(name=name, joins=int(len(oks)), join_acc=float(oks.mean()), seconds=time.time() - t0, pages=pg)
    for label, conf in [*[(f"mcmc_T{T}", rec[T]) for T in temps], ("sinkhorn", sk), ("margin", mg)]:
        e, bins = ece(conf, oks)
        res[label] = dict(ece=e, brier=float(((np.array(conf) - oks) ** 2).mean()),
                          auc=float(roc_auc_score(oks, conf)) if 0 < oks.mean() < 1 else None,
                          review_99=budget(conf, oks, 0.99), review_999=budget(conf, oks, 0.999), bins=bins)
    return res

if __name__ == "__main__" and "--add" in sys.argv:
    # add sets to an existing result at its D3-chosen temperature (no re-fit)
    path = f"runs/global_solve/posterior_{TAG}.json"
    out = json.load(open(path))
    for name in sys.argv[sys.argv.index("--add") + 1:]:
        r = run(name, [out["T_star"]]); out[name] = r
        k = f"mcmc_T{out['T_star']}"
        print(name, "join acc", round(r["join_acc"], 4), {m: round(v, 4) for m, v in r[k].items() if m in ("ece", "brier", "auc")}, flush=True)
    json.dump(out, open(path, "w"), indent=1)
elif __name__ == "__main__":
    out = {}
    dev = run("s_cdip", TEMPS)
    t_star = min(TEMPS, key=lambda T: dev[f"mcmc_T{T}"]["ece"])
    out["D3_dev"] = dev; out["T_star"] = t_star
    print("D3 dev:", {T: round(dev[f"mcmc_T{T}"]["ece"], 4) for T in TEMPS}, "T* =", t_star, flush=True)
    for name in ["s_marques", "s_isri_ocr"]:
        r = run(name, [t_star]); out[name] = r
        print(name, "join acc", round(r["join_acc"], 4), {k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in r[k].items() if m != "bins"}
                                                       for k in [f"mcmc_T{t_star}", "sinkhorn", "margin"]}, flush=True)
    json.dump(out, open(f"runs/global_solve/posterior_{TAG}.json", "w"), indent=1)

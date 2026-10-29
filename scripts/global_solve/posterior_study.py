"""Per-page posterior join marginals (MCMC) vs Sinkhorn and margin confidence:
reliability, ECE, Brier, error-ranking AUC, review curve, and page entropy flags."""
import json, sys, time
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from strip.benchmark import page_instances
from strip.contract import GroundTruth
from strip.global_solve import Compat, join_confidence, page_posterior, synthetic_compat

def reliability(conf, ok, bins=5):
    conf, ok = np.asarray(conf), np.asarray(ok, float)
    edges = np.linspace(0, 1, bins + 1)
    out, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf >= lo) & ((conf < hi) | (hi == 1))
        if sel.any():
            out.append(dict(bin=f"{lo:.1f}-{hi:.1f}", n=int(sel.sum()), conf=float(conf[sel].mean()), acc=float(ok[sel].mean())))
            ece += sel.mean() * abs(conf[sel].mean() - ok[sel].mean())
    brier = float(((conf - ok) ** 2).mean())
    auc = roc_auc_score(ok, conf) if 0 < ok.mean() < 1 else float("nan")
    return dict(bins=out, ece=float(ece), brier=brier, auc=float(auc))

def review(conf, ok, fracs=(0.05, 0.1, 0.25)):
    o = np.argsort(conf); ok = np.asarray(ok)[o]
    return {f: float((ok.sum() + (~ok[:int(round(f * len(ok)))]).sum()) / len(ok)) for f in fracs}

def run(label, ids, L, gt):
    pos = {p: k for k, p in enumerate(ids)}
    rec = {"mcmc": [], "sinkhorn": [], "margin": [], "ok": []}
    pages = []
    t0 = time.time()
    for pid, truth in page_instances(gt).items():
        nodes = np.array([pos[p] for p in truth])
        rng = np.random.default_rng(len(pages)); nodes = nodes[rng.permutation(len(nodes))]
        sub = L[np.ix_(nodes, nodes)]
        post = page_posterior(sub, time_limit=2, seed=len(pages))
        order = post["order"]
        tj = {(nodes.tolist().index(pos[a]), nodes.tolist().index(pos[b])) for a, b in zip(truth, truth[1:])}
        joins = np.array(list(zip(order, order[1:])))
        ok = [tuple(j) in tj for j in joins.tolist()]
        C = Compat.from_dense(sub)
        rec["mcmc"] += post["join_marginals"]
        rec["sinkhorn"] += join_confidence(C, joins, "sinkhorn", C.floor, k=len(nodes) - 1).tolist()
        rec["margin"] += join_confidence(C, joins, "margin", C.floor, k=len(nodes) - 1).tolist()
        rec["ok"] += ok
        pages.append(dict(page=pid, n=len(nodes), acc=float(np.mean(ok)), map_mass=post["map_mass"],
                          entropy=post["entropy_bound"], exp_wrong=post["expected_wrong_joins"],
                          rhat=post["rhat"], accept=post["accept"], seconds=post["seconds"]))
    ok = np.array(rec["ok"])
    res = {"label": label, "n_joins": int(len(ok)), "join_acc": float(ok.mean()),
           "seconds_total": time.time() - t0,
           "seconds_per_page": float(np.mean([p["seconds"] for p in pages])),
           "rhat_median": float(np.nanmedian([p["rhat"] for p in pages])),
           "rhat_gt_1.1": float(np.mean([p["rhat"] > 1.1 for p in pages]))}
    for k in ["mcmc", "sinkhorn", "margin"]:
        res[k] = reliability(rec[k], ok)
        res[k]["review"] = review(rec[k], ok)
    acc = np.array([p["acc"] for p in pages]); ent = np.array([p["entropy"] for p in pages])
    mm = np.array([p["map_mass"] for p in pages]); ew = np.array([p["exp_wrong"] for p in pages])
    nn = np.array([p["n"] for p in pages])
    res["spearman_entropy_vs_acc"] = float(spearmanr(ent / nn, acc).correlation)
    res["spearman_expwrong_vs_wrong"] = float(spearmanr(ew, (1 - acc) * (nn - 1)).correlation)
    flagged = mm < 0.5
    res["flagged_pages"] = int(flagged.sum()); res["pages"] = len(pages)
    res["acc_flagged"] = float(acc[flagged].mean()) if flagged.any() else None
    res["acc_unflagged"] = float(acc[~flagged].mean()) if (~flagged).any() else None
    res["expected_vs_actual_wrong"] = [float(ew.sum()), float(((1 - acc) * (nn - 1)).sum())]
    res["per_page"] = pages
    print(json.dumps({k: v for k, v in res.items() if k != "per_page"}), flush=True)
    return res

out = []
for name in ["s_isri_ocr", "s_cdip"]:
    z = np.load(f"runs/global_solve/compat_hand_{name}.npz")
    out.append(run(f"hand/{name}", [str(x) for x in z["ids"]], z["L"], GroundTruth.load(f"data/{name}/ground_truth.json")))
gt0 = GroundTruth.load("data/s_isri_ocr/ground_truth.json")
sizes = [len(t) for t in page_instances(gt0).values()]
ids, C, gt, _ = synthetic_compat(sizes, 0.7, tail="binormal", seed=11)
out.append(run("synthetic-binormal(calibrated)/D2-sized", ids, C.dense, gt))
json.dump(out, open("runs/global_solve/posterior_study.json", "w"), indent=1)

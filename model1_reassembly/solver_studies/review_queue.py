"""Review queue on the learned compatibility: per page (single-page protocol),
TSP order, MCMC join marginals at the D3 temperature (T_star = 0.5, from
posterior_learned.py) and margin confidences. Ranking variants are compared on
D3 (development); the chosen one is reported on D1, D2 and the Serbian test
sets (simulated shreds): share of joins reviewed to reach 99% and 99.9% join
precision, ECE of the marginals."""
import json, os, time
import numpy as np
from strip.benchmark import page_instances
from strip.contract import GroundTruth
from strip.global_solve import (Compat, join_confidence, mcmc_marginals, review_budget, review_order,
                                tsp_paths)

COMPAT = os.environ.get("COMPAT_DIR", "runs/compat")      # r2: runs/compat_r2
TAG = os.environ.get("RESULT_TAG", "")                  # r2: "_r2" on every output name
T = json.load(open(f"runs/global_solve/posterior_{os.environ.get('POSTERIOR_TAG', 'learned')}.json"))["T_star"]   # fitted on D3
SETS = {"s_cdip": "data/s_cdip", "s_marques": "data/s_marques", "s_isri_ocr": "data/s_isri_ocr",
        "sr_test_4mm": "runs/deep/sr_test_4mm", "sr_test_5.8mm": "runs/deep/sr_test_5.8mm",
        "sr_dev_4mm": "runs/deep/sr_dev_4mm"}

def collect(name, steps=20000):
    z = np.load(f"{COMPAT}/{name}.npz"); ids = [str(x) for x in z["ids"]]; L = z["L"]
    pos = {p: k for k, p in enumerate(ids)}
    gt = GroundTruth.load(f"{SETS[name]}/ground_truth.json")
    mc, mg, ok, page = [], [], [], []
    t0 = time.time()
    for k, (pid, truth) in enumerate(page_instances(gt).items()):
        rank = np.random.default_rng(k).permutation(len(truth))
        nodes = np.array([pos[truth[r]] for r in rank])
        sub = L[np.ix_(nodes, nodes)]
        order = tsp_paths(sub, time_limit=1)[0]
        post = mcmc_marginals(sub, [order, order, list(np.random.default_rng(k).permutation(order))],
                              steps=steps, temperature=T, seed=k)
        joins = np.array(list(zip(order, order[1:])))
        mc += [post["marginals"][a, b] for a, b in joins]
        mg += join_confidence(Compat.from_dense(sub), joins, "margin", -1e30, k=len(order) - 1).tolist()
        ok += [rank[b] == rank[a] + 1 for a, b in joins]
        page += [k] * len(joins)
    return np.array(mc), np.array(mg), np.array(ok), time.time() - t0

def variants(mc, mg):
    """The four rules of docs/evaluation_protocol.md ("Review-queue rule")."""
    return {"mcmc": np.argsort(mc, kind="stable"), "margin": np.argsort(mg, kind="stable"),
            "tiebreak": review_order(mc, mg, "tiebreak", 0.01),
            "rank_average": review_order(mc, mg, "rank_average")}


def budgets(mc, mg, ok):
    return {v: {"review_999": review_budget(o, ok, 0.999), "review_99": review_budget(o, ok, 0.99)}
            for v, o in variants(mc, mg).items()}


if __name__ == "__main__":
    # Rule choice (amended protocol): smallest review share at 99.9% on the pooled
    # development joins (D3 + Serbian dev, each join weighted equally), 99% breaks ties.
    out, data = {}, {}
    for name in ["s_cdip", "sr_dev_4mm", "s_marques", "s_isri_ocr", "sr_test_4mm", "sr_test_5.8mm"]:
        if not os.path.exists(f"{COMPAT}/{name}.npz"):
            print("skip", name, "(no scores)", flush=True)
            continue
        mc, mg, ok, sec = collect(name)
        np.savez_compressed(f"runs/global_solve/review{TAG}_{name}.npz", mcmc=mc, margin=mg, ok=ok)
        data[name] = (mc, mg, ok)
        out[name] = {"joins": int(len(ok)), "join_acc": float(ok.mean()), "seconds": sec, **budgets(mc, mg, ok)}
        print(name, json.dumps(out[name]), flush=True)
    pool = [np.concatenate([data[n][i] for n in ("s_cdip", "sr_dev_4mm") if n in data]) for i in range(3)]
    out["dev_pool"] = {"joins": int(len(pool[2])), **budgets(*pool)}
    rules = [k for k in out["dev_pool"] if k != "joins"]
    chosen = min(rules, key=lambda k: (out["dev_pool"][k]["review_999"], out["dev_pool"][k]["review_99"]))
    out["chosen_on_dev_pool"] = chosen
    out["T"] = T
    print("dev pool", json.dumps(out["dev_pool"]), "chosen:", chosen, flush=True)
    json.dump(out, open(f"runs/global_solve/review_queue{TAG}.json", "w"), indent=1)

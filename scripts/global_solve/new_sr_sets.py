"""The off-centre Serbian test sets with flips (data/shred_sr_test, clean): learned
compatibility over 2n views, orientation unknown (no per-strip orientation
evidence: pieces.orient_score is 0 on 98% of these strips).

Single page: GTSP / greedy per page. Accuracy is reported orientation-agnostic
(a page read upside down as a whole is the same reconstruction; the page's
reading direction is left to the text stage) and strict.
Mixed: greedy and GTSP (cluster strategy above the dense limit) with the
data-driven break, then page grouping (min_sim 0.4, chosen on D3).
Calibration at T = 0.5 (posterior_learned.json) and the review budget with the
margin rule (review_queue.json), per page, joins counted correct in either
orientation. usage: new_sr_sets.py [name [compat.npz [out.json]]]
(defaults: runs/compat/<name>.npz, runs/global_solve/<name>.json)"""
import json, sys, time
import numpy as np
from strip.benchmark import order_accuracy, page_instances
from strip.contract import GroundTruth
from strip.evaluate import evaluate
from strip.global_solve import (Compat, Settings, global_solve, join_confidence, mcmc_marginals,
                                order_nodes, review_budget, review_order, solve_pages, tsp_paths)

NAME = sys.argv[1] if len(sys.argv) > 1 else "shred_sr_test"
COMPAT = sys.argv[2] if len(sys.argv) > 2 else f"runs/compat/{NAME}.npz"
OUT = sys.argv[3] if len(sys.argv) > 3 else f"runs/global_solve/{NAME}.json"
T = json.load(open("runs/global_solve/posterior_learned.json"))["T_star"]


def load():
    z = np.load(COMPAT)
    ids = [str(x) for x in z["ids"]]
    gt = GroundTruth.load(f"data/{NAME}/ground_truth.json")
    sg = np.load(f"runs/global_solve/sig_{NAME}.npz")
    pos = {str(p): k for k, p in enumerate(sg["ids"])}
    o = np.array([pos[p] for p in ids])
    return ids, z["L"], gt, sg["S"][o], sg["width"][o]


def single_page(ids, C, gt):
    pos = {p: k for k, p in enumerate(ids)}
    res = {}
    for m in ["greedy", "tsp"]:
        agn, strict = [], []
        for k, (pid, truth) in enumerate(page_instances(gt).items()):
            pieces = np.array([pos[p] for p in truth])
            pieces = pieces[np.random.default_rng(k).permutation(len(pieces))]
            nodes = np.sort(np.concatenate([2 * pieces, 2 * pieces + 1]))
            sub = Compat.from_dense(C.sub(nodes), True)
            chain = order_nodes(sub, Settings(method=m, time_limit=2), mixed=False)[0]
            order = [ids[nodes[v] // 2] for v in chain]
            a = order_accuracy(order, truth)
            agn.append(max(a, order_accuracy(order[::-1], truth)))
            strict.append(a)
        res[m] = dict(agnostic_mean=float(np.mean(agn)), agnostic_sd=float(np.std(agn)),
                      strict_mean=float(np.mean(strict)))
        print("single page", m, json.dumps(res[m]), flush=True)
    return res


def mixed(ids, L, gt, S, W):
    best = np.max(np.where(np.isfinite(L), L, -1e9), 1)
    brk = float(np.percentile(best, 15))
    page_w = 2480.0
    out = {}
    for name, fn in [("greedy", lambda s: global_solve(ids, L, True, s)),
                     ("tsp-cluster", lambda s: global_solve(ids, L, True, s)),
                     ("tsp-cluster + page grouping", lambda s: solve_pages(ids, L, S, s, W, page_w, 0.4, allow_flips=True))]:
        s = Settings(method="greedy" if name == "greedy" else "tsp", strategy="cluster",
                     break_logodds=brk, time_limit=20)
        t = time.time()
        ev = evaluate(gt, fn(s))
        out[name] = dict(nb=ev["neighbor_accuracy"], strict=ev["strict_neighbor_acc"], page_ari=ev["page_ari"],
                         perfect=ev["perfect_page_rate"], lit=ev["literature_accuracy"],
                         chains_per_page=ev["mean_chains_per_page"], seconds=time.time() - t)
        print("mixed", name, json.dumps(out[name]), flush=True)
    return out


def calibration(ids, C, gt):
    pos = {p: k for k, p in enumerate(ids)}
    mc, mg, ok = [], [], []
    for k, (pid, truth) in enumerate(page_instances(gt).items()):
        pieces = np.array([pos[p] for p in truth])
        pieces = pieces[np.random.default_rng(k).permutation(len(pieces))]
        nodes = np.sort(np.concatenate([2 * pieces, 2 * pieces + 1]))
        sub = C.sub(nodes)
        order = [x for c in tsp_paths(sub, True, None, time_limit=2) for x in c]
        rng = np.random.default_rng(k)
        post = mcmc_marginals(sub, [order, order, list(rng.permutation(order))], flips=True,
                              steps=20000, temperature=T, seed=k)
        joins = np.array(list(zip(order, order[1:])))
        rank = {pos[p]: r for r, p in enumerate(truth)}
        for a, b in joins:
            pa, pb = nodes[a] // 2, nodes[b] // 2
            ok.append(abs(rank[pa] - rank[pb]) == 1)        # true contact, either orientation
            mc.append(post["marginals"][a, b])
        mg += join_confidence(Compat.from_dense(sub, True), joins, "margin", -1e30, k=len(nodes) - 1).tolist()
    mc, mg, ok = np.array(mc), np.array(mg), np.array(ok)
    e = 0.0
    for lo in np.linspace(0, 0.9, 10):
        sel = (mc >= lo) & ((mc < lo + 0.1) | (lo >= 0.9))
        if sel.any():
            e += sel.mean() * abs(mc[sel].mean() - ok[sel].mean())
    from sklearn.metrics import roc_auc_score
    res = dict(joins=int(len(ok)), join_acc=float(ok.mean()), T=T, ece=float(e),
               brier=float(((mc - ok) ** 2).mean()), auc=float(roc_auc_score(ok, mc)))
    for rule in ["margin", "rank_average", "tiebreak", "mcmc"]:
        o = review_order(mc, mg, rule)
        res[f"review_{rule}"] = dict(r999=review_budget(o, ok, 0.999), r99=review_budget(o, ok, 0.99))
    print("calibration", json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    ids, L, gt, S, W = load()
    C = Compat.from_dense(L, True)
    out = {"single_page": single_page(ids, C, gt), "calibration": calibration(ids, C, gt),
           "mixed": mixed(ids, L, gt, S, W)}
    json.dump(out, open(OUT, "w"), indent=1)

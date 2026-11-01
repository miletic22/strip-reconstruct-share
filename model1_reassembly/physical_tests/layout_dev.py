"""Channels 3 (page ends from widths and edge straightness) and 4 (page layout) on a
development set: out-of-fold (two folds over pages) position estimates, layout llr
and page-end llr, and the row top-1 of the true successor with EdgeNet alone and with
each channel added, overall and by cut kind (Serbian sets: cuts.json).

    uv run python model1_reassembly/physical_tests/layout_dev.py sr_dev_duplex [--model logistic|gbm]
"""
import argparse
import json
import sys
from collections import defaultdict

import numpy as np

from common import OUT, ROOT, SETS, baseline, feats
from strip.contract import GroundTruth
from strip.physical import (apply_logistic, end_features, end_labels, end_llr, fit_logistic,
                            layout_pair_features, occupancy, positives, sample_pairs,
                            strip_layout_features, views)


def cut_kinds(name, K):
    from strip.shredder import cut_kind
    p = ROOT / SETS[name][0] / "cuts.json"
    if not p.exists():
        return np.array(["?"] * len(K))
    cuts = json.loads(p.read_text())
    return np.array(["gap" if k == "gap" else cut_kind(cuts[a]["bottom_ink"]) if a in cuts else "?"
                     for a, b, k in K])


def node_targets(gt, ids_nodes, flips):
    u = []
    for k, p in enumerate(ids_nodes):
        t = gt.pieces[p]
        x = t.strip_index / max(t.n_strips - 1, 1)
        up = (k % 2 == int(t.flipped)) if flips else True
        u.append(x if up else 1 - x)
    return np.array(u, np.float32)


def top1_by(L, I, J, kinds, flips, rows=None):
    L = L.copy()
    np.fill_diagonal(L, -np.inf)
    if flips:
        q = np.arange(len(L))
        L[q, q ^ 1] = -np.inf
    hit = L[I].argmax(1) == J
    out = {"all": float(hit.mean())}
    for k in sorted(set(kinds)):
        out[k] = (int((kinds == k).sum()), round(float(hit[kinds == k].mean()), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--model", choices=["logistic", "gbm"], default="logistic")
    a = ap.parse_args()
    name = a.set
    if SETS[name][2] != "dev":
        sys.exit(f"{name} is not a development set")
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    z = baseline(name)
    flips = bool(z["flips"])
    f = views(feats(name), flips)
    ids = [str(x) for x in z["ids"]]
    nodes = [str(x) for x in f["ids"]]
    gt = GroundTruth.load(ROOT / SETS[name][0] / "ground_truth.json")
    I, J, K = positives(gt, ids, flips, kinds=True)
    kinds = cut_kinds(name, K)
    m = len(z["llr"])
    llr_e = z["llr"].astype(np.float64)
    pages = sorted(gt.pages)
    fold_of = {p: k % 2 for k, p in enumerate(pages)}
    node_fold = np.array([fold_of[gt.pieces[p].page_id] for p in nodes])
    rng = np.random.default_rng(0)
    si, sj, sy, sw = sample_pairs(m, I, J, 300_000, rng, flips, hard=llr_e, n_hard=10 * m)

    occ = occupancy(f)
    X1 = strip_layout_features(f, occ)
    u = node_targets(gt, nodes, flips)
    u_hat = np.zeros(m, np.float32)
    for k in (0, 1):
        tr = node_fold == k
        reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X1[tr], u[tr])
        u_hat[~tr] = reg.predict(X1[~tr])
    res = {"set": name, "position": {"mae": float(np.abs(u_hat - u).mean()),
                                     "mae_const": float(np.abs(u - np.median(u)).mean()),
                                     "r2": float(1 - ((u_hat - u) ** 2).sum() / ((u - u.mean()) ** 2).sum())}}
    print(res["position"], flush=True)

    # layout llr given EdgeNet's: fit P(join | llr_edge, layout) and keep the part
    # beyond llr_edge (llr_layout = combined - llr_edge), so the terms add up even
    # where layout and ink at the cut overlap
    P = layout_pair_features(occ, u_hat)
    P = np.concatenate([np.clip(llr_e, -30, 30)[..., None].astype(np.float32), P], axis=-1)
    llr_l = np.zeros((m, m))
    for k in (0, 1):
        tr = node_fold[si] == k
        X, y, w = P[si[tr], sj[tr]], sy[tr], sw[tr]
        rows = np.where(node_fold != k)[0]
        if a.model == "gbm":
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                 l2_regularization=1.0, random_state=0)
            clf.fit(X, y, sample_weight=w / w.mean())
            pi = (w * y).sum() / w.sum()
            for r0 in range(0, len(rows), 256):
                rr = rows[r0:r0 + 256]
                pr = clf.predict_proba(P[rr].reshape(-1, P.shape[-1]))[:, 1].reshape(len(rr), m)
                pr = np.clip(pr, 1e-12, 1 - 1e-12)
                llr_l[rr] = np.log(pr / (1 - pr)) - np.log(pi / (1 - pi)) - llr_e[rr]
        else:
            cal = fit_logistic(X, y, w)
            llr_l[rows] = apply_logistic(P[rows], cal) - llr_e[rows]

    # page ends: per-node llr for its bottom (row term) and top (column term)
    end_row, end_col = np.zeros(m), np.zeros(m)
    for side, tgt in (("bottom", end_row), ("top", end_col)):
        Xe, ye = end_features(f, side), end_labels(gt, nodes, flips, side)
        if ye.sum() < 10:              # page edges all dropped with the blank margins
            res[f"end_{side}_rate"] = float(ye.mean())
            continue
        for k in (0, 1):
            tr = node_fold == k
            cal = fit_logistic(Xe[tr], ye[tr].astype(float))
            pe = 1 / (1 + np.exp(-(apply_logistic(Xe[~tr], cal) + np.log(cal["pi"] / (1 - cal["pi"])))))
            tgt[~tr] = end_llr(pe, cal["pi"])
        from sklearn.metrics import roc_auc_score
        res[f"end_{side}_auc"] = float(roc_auc_score(ye, -tgt)) if 0 < ye.sum() < len(ye) else None
        res[f"end_{side}_rate"] = float(ye.mean())
    L_end = end_row[:, None] + end_col[None, :]
    rows_eval = slice(None)
    res["top1"] = {"edge": top1_by(llr_e, I, J, kinds, flips),
                   "edge+layout": top1_by(llr_e + llr_l, I, J, kinds, flips),
                   "edge+ends": top1_by(llr_e + L_end, I, J, kinds, flips),
                   "edge+layout+ends": top1_by(llr_e + llr_l + L_end, I, J, kinds, flips)}
    # independence: logistic on the sampled pairs with the terms as features
    Xi = np.column_stack([llr_e[si, sj], llr_l[si, sj], L_end[si, sj]])
    cal = fit_logistic(Xi, sy, sw)
    res["independence_weights"] = (np.array(cal["w"]) / np.array(cal["sd"])).round(3).tolist()
    for k, v in res["top1"].items():
        print(k, v, flush=True)
    print({k: v for k, v in res.items() if k not in ("top1",)}, flush=True)
    (OUT / f"layout_dev_{name}_{a.model}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

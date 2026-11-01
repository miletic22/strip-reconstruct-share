"""Channel 1 (cut-contour fit) on the development set: choose the high-pass scale and
the shift window, and look at what the contour alone and with EdgeNet does.

    uv run python model1_reassembly/physical_tests/contour_dev.py s_cdip [--out runs/physical/contour_dev_s_cdip.json]

Settings are compared by two-fold cross-validation over pages of the dev set: the
contour llr is fitted on the pages of one fold and the top-1 of the true successor
(row argmax over the whole pile of llr_edge + llr_contour) is measured on the rows of
the other fold's strips.
"""
import argparse
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from common import OUT, ROOT, SETS, baseline, feats
from strip.contract import GroundTruth
from strip.physical import (apply_logistic, contour_corr, fit_logistic, highpass, pair_features, positives,
                            sample_pairs, views)

SIGMAS = [4, 8, 16, 32, 64]
WINDOWS = [0, 2, 4, 8, 16]


def top1(L, I, J, flips, rows=None):
    L = L.copy()
    np.fill_diagonal(L, -np.inf)
    if flips:
        k = np.arange(len(L))
        L[k, k ^ 1] = -np.inf
    hit = L[I].argmax(1) == J
    return float(hit[rows].mean() if rows is not None else hit.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--out", type=Path if False else str, default=None)
    ap.add_argument("--sigmas", type=float, nargs="+", default=SIGMAS)
    ap.add_argument("--windows", type=int, nargs="+", default=WINDOWS)
    ap.add_argument("--segments", type=int, nargs="+", default=[1])
    a = ap.parse_args()
    name = a.set
    if SETS[name][2] != "dev":
        sys.exit(f"{name} is not a development set")
    z = baseline(name)
    flips = bool(z["flips"])
    f = views(feats(name), flips)
    ids = [str(x) for x in z["ids"]]
    gt = GroundTruth.load(ROOT / SETS[name][0] / "ground_truth.json")
    I, J = positives(gt, ids, flips)
    m = len(z["llr"])
    llr_e = z["llr"].astype(np.float64)
    pages = sorted(gt.pages)
    fold_of = {p: k % 2 for k, p in enumerate(pages)}
    node_page = np.repeat([gt.pieces[p].page_id for p in ids], 2 if flips else 1)
    node_fold = np.array([fold_of[p] for p in node_page])
    rng = np.random.default_rng(0)
    si, sj, sy, sw = sample_pairs(m, I, J, 200_000, rng, flips)
    base = {"top1_edge": top1(llr_e, I, J, flips)}
    print(name, base, flush=True)
    res = {"set": name, "baseline": base, "grid": []}
    for sigma, seg in [(s_, g_) for s_ in a.sigmas for g_ in a.segments]:
        bh, th = highpass(f["bottom"], sigma), highpass(f["top"], sigma)
        for w, C in contour_corr(bh, th, a.windows, seg).items():
            if flips:
                from strip.deep.compat import symmetrize_views
                C = symmetrize_views(C)
            X = pair_features(C, flips)
            r = {"sigma": sigma, "window": w, "segments": seg,
                 "auc_vs_random": float(roc_auc_score(sy, C[si, sj], sample_weight=sw)),
                 "top1_contour": top1(C, I, J, flips)}
            # two-fold CV over pages
            hits = np.zeros(len(I), bool)
            for k in (0, 1):
                tr = node_fold[si] == k
                cal = fit_logistic(X[si[tr], sj[tr]], sy[tr], sw[tr])
                Lc = apply_logistic(X, cal)
                rows = node_fold[I] != k
                Lsum = llr_e + Lc
                np.fill_diagonal(Lsum, -np.inf)
                if flips:
                    q = np.arange(m)
                    Lsum[q, q ^ 1] = -np.inf
                hits[rows] = Lsum[I[rows]].argmax(1) == J[rows]
            r["top1_cv_combined"] = float(hits.mean())
            res["grid"].append(r)
            print(json.dumps(r), flush=True)
    out = Path(a.out) if a.out else OUT / f"contour_dev_{name}.json"
    if out.exists():
        res["grid"] = json.loads(out.read_text())["grid"] + res["grid"]
    out.write_text(json.dumps(res, indent=1))


from pathlib import Path

if __name__ == "__main__":
    main()

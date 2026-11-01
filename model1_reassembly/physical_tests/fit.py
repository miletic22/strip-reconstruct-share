"""Fit the physical channels on development data only and freeze them.

    uv run python model1_reassembly/physical_tests/fit.py            # -> runs/physical/calib_{real,sr,sr_flip}.json

  real     D3 (S-CDIP): contour (settings from contour_dev.py on D3) and page ends;
           used for D1 and D2
  sr       runs/duplex/sr_dev_duplex (simulated, training-side pages, blank strips
           dropped, no flips): contour (settings from contour_dev.py on it); page ends
           cannot be fitted (no page edge survives the blank-strip drop); used for
           sr_test_4mm and the full duplex test documents
  sr_flip  data/shred_sr_dev_damaged (simulated, training-side pages, blank strips kept,
           flips, damage): contour with the sr settings, and page ends; used for
           shred_sr_test and shred_sr_test_damaged

Each file also records the independence check: a logistic regression of the true
join on [llr_edge, llr_contour, llr_end_row + llr_end_col] over sampled pairs of the
dev set; weights near 1 mean the terms may simply be added.
"""
import json

import numpy as np

from common import OUT, ROOT, SETS, baseline, feats
from strip.contract import GroundTruth
from strip.physical import (contour_llr, ends_llr, fit_contour, fit_ends, fit_logistic, positives,
                            sample_pairs, views)

PLAN = {
    "real": ("s_cdip", {"sigma": 16, "window": 32, "segments": 1}, True),
    "sr": ("sr_dev_duplex", {"sigma": 64, "window": 8, "segments": 1}, False),
    "sr_flip": ("shred_sr_dev_damaged", {"sigma": 64, "window": 8, "segments": 1}, True),
}


def top1(L, I, J, flips):
    L = L.copy()
    np.fill_diagonal(L, -np.inf)
    if flips:
        q = np.arange(len(L))
        L[q, q ^ 1] = -np.inf
    return float((L[I].argmax(1) == J).mean())


def main():
    for tag, (name, cs, ends) in PLAN.items():
        assert SETS[name][2] == "dev"
        z = baseline(name)
        flips = bool(z["flips"])
        f = views(feats(name), flips)
        ids = [str(x) for x in z["ids"]]
        nodes = [str(x) for x in f["ids"]]
        gt = GroundTruth.load(ROOT / SETS[name][0] / "ground_truth.json")
        I, J = positives(gt, ids, flips)
        cal = {"dev": name, "contour": fit_contour(f, I, J, flips, **cs)}
        lc = contour_llr(f, cal["contour"], flips)
        le = z["llr"].astype(np.float64)
        terms = {"edge": le, "contour": lc}
        if ends:
            cal["ends"] = fit_ends(f, gt, nodes, flips)
            r, c = ends_llr(f, cal["ends"])
            terms["ends"] = r[:, None] + c[None, :]
        si, sj, sy, sw = sample_pairs(len(le), I, J, 300_000, np.random.default_rng(1), flips)
        X = np.column_stack([np.clip(t[si, sj], -50, 50) for t in terms.values()])
        ind = fit_logistic(X, sy, sw)
        # the same on the pairs that decide the solution: true joins and every row's
        # top 10 by the summed llr (unweighted)
        tot = sum(terms.values())
        np.fill_diagonal(tot, -np.inf)
        if flips:
            q = np.arange(len(tot))
            tot[q, q ^ 1] = -np.inf
        top = np.argpartition(-tot, 10, axis=1)[:, :10]
        ci = np.concatenate([I, np.repeat(np.arange(len(tot)), 10)])
        cj = np.concatenate([J, top.ravel()])
        pos = set(zip(I.tolist(), J.tolist()))
        cy = np.array([(a, b) in pos for a, b in zip(ci.tolist(), cj.tolist())], float)
        _, first = np.unique(ci * len(tot) + cj, return_index=True)
        ci, cj, cy = ci[first], cj[first], cy[first]
        Xc = np.column_stack([np.clip(t[ci, cj], -50, 50) for t in terms.values()])
        indc = fit_logistic(Xc, cy)
        del tot
        cal["independence"] = {"terms": list(terms),
                               "weights_all_pairs": (np.array(ind["w"]) / np.array(ind["sd"])).round(3).tolist(),
                               "weights_top10_candidates": (np.array(indc["w"]) / np.array(indc["sd"])).round(3).tolist(),
                               "n_candidates": int(len(cy)), "candidate_true_share": float(cy.mean())}
        acc = {"edge": top1(le, I, J, flips), "edge+contour": top1(le + lc, I, J, flips)}
        if ends:
            acc["edge+contour+ends"] = top1(le + lc + terms["ends"], I, J, flips)
        cal["dev_top1_in_sample"] = acc
        (OUT / f"calib_{tag}.json").write_text(json.dumps(cal, indent=1))
        print(tag, json.dumps({"independence": cal["independence"], "top1": acc}), flush=True)
        del z, f, terms, lc


if __name__ == "__main__":
    main()

"""Check that a saved review file (runs/global_solve/review_<name>.npz, written by
solver_studies/review_queue.py) comes from a given compat file: recompute the per-page TSP order
and margin confidences as review_queue.collect does and compare.

    uv run python model1_reassembly/audit/review_provenance.py s_isri_ocr data/s_isri_ocr \
        runs/compat/s_isri_ocr.npz runs/global_solve/review_s_isri_ocr.npz

The MCMC marginals are not recomputed (20,000 steps per page); margins and right/wrong labels are."""

import sys

import numpy as np

from strip.benchmark import page_instances
from strip.contract import GroundTruth
from strip.global_solve import Compat, join_confidence, tsp_paths


def main() -> None:
    name, ds, compat, review = sys.argv[1:5]
    z = np.load(compat)
    ids, L = [str(x) for x in z["ids"]], z["L"]
    pos = {p: k for k, p in enumerate(ids)}
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    mg, ok = [], []
    for k, (pid, truth) in enumerate(page_instances(gt).items()):
        rank = np.random.default_rng(k).permutation(len(truth))
        nodes = np.array([pos[truth[r]] for r in rank])
        sub = L[np.ix_(nodes, nodes)]
        order = tsp_paths(sub, time_limit=1)[0]
        joins = np.array(list(zip(order, order[1:])))
        mg += join_confidence(Compat.from_dense(sub), joins, "margin", -1e30, k=len(order) - 1).tolist()
        ok += [rank[b] == rank[a] + 1 for a, b in joins]
    r = np.load(review)
    mg, ok = np.array(mg), np.array(ok)
    same_n = len(mg) == len(r["margin"])
    print(name, {"joins": len(mg), "saved_joins": len(r["margin"]),
                 "max_abs_margin_diff": float(np.abs(mg - r["margin"]).max()) if same_n else None,
                 "labels_equal": bool((ok == r["ok"]).all()) if same_n else None})


if __name__ == "__main__":
    main()

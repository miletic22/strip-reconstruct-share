"""Duplicate copies (original + photocopy shredded with the same cuts): twin
detection from compatibility, and the merge policy vs letting either twin be a
neighbour. Metric: content-equivalent neighbour accuracy (a twin's neighbour is
right). Mixed pile, TSP, no cut."""
import json, time
import numpy as np
from strip.benchmark import page_instances
from strip.contract import GroundTruth
from strip.evaluate import evaluate
from strip.global_solve import (Compat, Settings, add_twins, content_accuracy, detect_twins,
                                global_solve, solve_with_twins, synthetic_compat, NEG)

def sources():
    gt0 = GroundTruth.load("data/s_isri_ocr/ground_truth.json")
    sizes = [len(t) for t in page_instances(gt0).values()]
    ids, C, gt, _ = synthetic_compat(sizes, 0.9, tail="binormal", seed=3)
    yield "synthetic D2-sized (top-1 0.9)", ids, C.dense, gt
    z = np.load("runs/global_solve/compat_hand_s_isri_ocr.npz")
    yield "real s_isri_ocr (hand)", [str(x) for x in z["ids"]], z["L"], gt0

rows = []
for label, ids0, L0, gt0 in sources():
    for frac, noise in [(0.3, 0.3), (0.3, 1.0), (1.0, 0.3)]:
        ids, L, gt, content, twin_of = add_twins(ids0, L0, gt0, frac, noise, seed=1)
        pos = {p: k for k, p in enumerate(ids)}
        truth_pairs = {tuple(sorted((pos[a], pos[b]))) for a, b in twin_of.items()}
        t = time.time()
        found = detect_twins(Compat.from_dense(L), k=10, tau=0.8)
        det_s = time.time() - t
        fs = {tuple(sorted(p)) for p in found}
        s = Settings(method="tsp", break_logodds=NEG, time_limit=20)
        row = dict(source=label, twin_page_frac=frac, noise=noise, n=len(ids),
                   twins_true=len(truth_pairs), twins_found=len(fs),
                   twin_precision=len(fs & truth_pairs) / max(len(fs), 1),
                   twin_recall=len(fs & truth_pairs) / max(len(truth_pairs), 1), detect_s=det_s)
        for policy in ["either", "merge-detected", "merge-oracle"]:
            t = time.time()
            if policy == "either":
                sol = global_solve(ids, L, False, s)
            else:
                pairs = found if policy == "merge-detected" else list(truth_pairs)
                sol = solve_with_twins(ids, L, pairs, s)
            row[policy] = dict(content_acc=content_accuracy(gt, sol, content),
                               nb=evaluate(gt, sol)["neighbor_accuracy"], s=time.time() - t)
        rows.append(row)
        print(json.dumps(row), flush=True)
json.dump(rows, open("runs/global_solve/twins.json", "w"), indent=1)

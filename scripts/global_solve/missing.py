"""Missing strips: accuracy and gap detection at drop rates 0/5/10/20%.

Sources: synthetic (calibrated binormal, top-1 0.9, D2-sized pages), and the
real D2/D3 strips (hand-crafted compatibility) with random removal. Widths:
synthetic strips have known widths summing to the page (A4: 210 mm); D2/D3 use
the measured strip extent (y_bottom - y_top, +1% noise) and the page height.

Per page (single-page protocol; the page's remaining strips solved alone with
TSP): neighbour accuracy on non-gap pairs, the share of gap pairs joined, and
gap flags: precision/recall against the gap joins in the order, and the
estimated vs true number of missing strips per page.
usage: missing.py [--quick]"""
import json, sys, time
import numpy as np
from strip.benchmark import page_instances
from strip.contract import GroundTruth
from strip.evaluate import true_pairs
from strip.global_solve import (Compat, Settings, drop_strips, gap_flags, order_nodes,
                                synthetic_compat)

PATTERN = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "runs/global_solve/compat_hand_{name}.npz"
TAG = "learned" if "runs/compat" in PATTERN else "hand"
BY_COUNT = "--outliers-only" not in sys.argv
SUFFIX = "" if BY_COUNT else "_outliers"


def sources():
    gt0 = GroundTruth.load("data/s_isri_ocr/ground_truth.json")
    sizes = [len(t) for t in page_instances(gt0).values()]
    ids, C, gt, _ = synthetic_compat(sizes, 0.9, tail="binormal", seed=3)
    rng = np.random.default_rng(0)
    w = {}
    for pg in gt.pages.values():
        x = 1 + rng.normal(0, 0.03, len(pg.strip_ids))
        x = 210.0 * x / x.sum()
        for p, v in zip(pg.strip_ids, x):
            w[p] = v
    yield "synthetic (top-1 0.9)", ids, C.dense, gt, w, lambda pg: 210.0
    for name in ["s_cdip", "s_isri_ocr"]:
        z = np.load(PATTERN.format(name=name))
        gt = GroundTruth.load(f"data/{name}/ground_truth.json")
        w = {p: (t.y_bottom - t.y_top) for p, t in gt.pieces.items()}
        yield f"real {name} ({TAG})", [str(x) for x in z["ids"]], z["L"], gt, w, lambda pg: float(pg.height_px)

rows = []
rng = np.random.default_rng(1)
for label, ids0, L0, gt0, w0, page_w in sources():
    for frac in [0.0, 0.05, 0.10, 0.20]:
        ids, L, gt, dropped = drop_strips(ids0, L0, gt0, frac, seed=int(frac * 100))
        pos = {p: k for k, p in enumerate(ids)}
        widths_all = np.array([w0[p] * (1 + rng.normal(0, 0.01)) for p in ids])
        nongap_hit = nongap = gap_hit = gap_n = 0
        fl_tp = fl_n = fl_err = gaps_in_order = 0
        est_err, true_missing_tot, est_tot = [], 0, 0
        t0 = time.time()
        for pid, pg in gt.pages.items():
            present = [x for x in pg.strip_ids if x is not None]
            if len(present) < 2:
                continue
            nodes = np.array([pos[p] for p in present])
            nodes = nodes[rng.permutation(len(nodes))]
            sub = L[np.ix_(nodes, nodes)]
            chain = order_nodes(Compat.from_dense(sub), Settings(method="tsp", time_limit=1), mixed=False)[0]
            order = [ids[nodes[v]] for v in chain]
            truth = {}
            prev, gap = None, False
            for x in pg.strip_ids:
                if x is None:
                    gap = prev is not None
                    continue
                if prev is not None:
                    truth[(prev, x)] = gap
                prev, gap = x, False
            joined = set(zip(order, order[1:]))
            for pair, is_gap in truth.items():
                if is_gap:
                    gap_n += 1; gap_hit += pair in joined
                else:
                    nongap += 1; nongap_hit += pair in joined
            g = gap_flags(sub, [chain], widths_all[nodes], page_w(pg), by_count=BY_COUNT)
            flagged = {(ids[nodes[f["after"]]], ids[nodes[f["before"]]]) for f in g["flags"]}
            gap_joins = {p for p in joined if truth.get(p) is True}
            gaps_in_order += len(gap_joins)
            fl_n += len(flagged)
            fl_tp += len(flagged & gap_joins)
            fl_err += len({p for p in flagged if truth.get(p) is not False})
            n_true_missing = sum(x is None for x in pg.strip_ids)
            est = g["chains"][0]["est_missing"]
            est_err.append(abs(est - n_true_missing))
            true_missing_tot += n_true_missing
            est_tot += est
        row = dict(source=label, drop=frac, n_dropped=len(dropped),
                   acc_nongap=nongap_hit / max(nongap, 1), gap_pairs_joined=gap_hit / max(gap_n, 1),
                   flags=fl_n, flag_precision_gap=fl_tp / max(fl_n, 1),
                   flag_precision_any_error=fl_err / max(fl_n, 1),
                   flag_recall_gap=fl_tp / max(gaps_in_order, 1), gap_joins_in_order=gaps_in_order,
                   missing_true=true_missing_tot, missing_est=est_tot,
                   count_mae_per_page=float(np.mean(est_err)), seconds=time.time() - t0)
        rows.append(row)
        print(json.dumps(row), flush=True)
json.dump(rows, open(f"runs/global_solve/missing_{TAG}{SUFFIX}.json", "w"), indent=1)

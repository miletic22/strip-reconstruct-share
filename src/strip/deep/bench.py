"""Evaluate compatibility matrices (compat.py output) against ground truth.

    python -m strip.deep.bench <dataset> <compat.npz> [<compat.npz> ...] [--out runs/compat/bench_<name>.json]

Per matrix:
  standalone    for every true adjacent pair (i, j) of a page (benchmark protocol:
                blank strips were dropped, so a pair across a dropped strip
                counts, as in benchmark.page_instances), rank of j in row i:
                top-1 / top-5 among the same page's strips and among all strips.
                Also given without the pairs across a gap.
  single-page   benchmark.single_page (mean ± sd over pages of the share of the
                n - 1 adjacencies that are true neighbours) with
                  - greedy: nearest-neighbour path from every start, best kept,
                    then Or-opt moves (a simple solver)
                  - tsp: global_solve (open-path ATSP with LKH), when available
Ablation rows (from one npz with both models): "edgenet" (L from EdgeNet only),
"pairnet" (PairNet logit on EdgeNet's candidates, EdgeNet elsewhere far below),
"edgenet+pairnet" (the calibrated combination, the file's L).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..benchmark import page_instances, single_page
from ..contract import GroundTruth
from ..evaluate import true_pairs

PUBLISHED = {
    "s_marques": {"Paixao CVPR 2020": (93.14, 12.93), "SIB 2018": (96.78, 4.44)},
    "s_isri_ocr": {"Paixao CVPR 2020": (95.39, 6.02), "SIB 2018": (94.78, 6.78)},
}


def variants(z) -> dict[str, np.ndarray]:
    out = {}
    m = len(z["L"])
    S = z["S_edge"].astype(np.float64)
    if "llr" in z.files:
        # EdgeNet-only log-odds: llr where PairNet was not used is exactly that
        sp = z["S_pair"]
        if np.isnan(sp).all():
            out["edgenet"] = z["L"].astype(np.float64)
        else:
            out["edgenet+pairnet"] = z["L"].astype(np.float64)
            out["edgenet"] = S.copy()
            pair_only = np.where(np.isnan(sp), -1e3 + 1e-6 * S, sp)
            np.fill_diagonal(pair_only, -1e4)
            out["pairnet"] = pair_only
    else:
        out["L"] = z["L"].astype(np.float64)
    for v in out.values():
        np.fill_diagonal(v, -np.inf)
    return out


def balanced(L: np.ndarray) -> np.ndarray:
    """Sinkhorn-balanced log-scores (solver.sinkhorn on the calibrated probabilities):
    top-1 on these is invariant to per-strip bias ("hub" strips that are everyone's
    best match)."""
    from ..solver import sinkhorn
    P = 1 / (1 + np.exp(-np.clip(np.where(np.isfinite(L), L, -50), -50, 50)))
    np.fill_diagonal(P, 0)
    B = np.log(sinkhorn(P) + 1e-300)
    np.fill_diagonal(B, -np.inf)
    return B


def standalone(L: np.ndarray, ids: list[str], gt: GroundTruth, sk: bool = True) -> dict:
    out = _standalone(L, ids, gt)
    if sk:
        b = _standalone(balanced(L), ids, gt)
        out.update({"sinkhorn_" + k: v for k, v in b.items() if k in ("same1", "all1", "all5")})
    return out


def _standalone(L: np.ndarray, ids: list[str], gt: GroundTruth) -> dict:
    pos = {p: k for k, p in enumerate(ids)}
    page = np.array([gt.pieces[p].page_id for p in ids])
    pairs = true_pairs(gt)
    r = {"same1": [], "same5": [], "all1": [], "all5": [], "gap": []}
    for (a, b), kind in pairs.items():
        i, j = pos[a], pos[b]
        row = L[i]
        rank_all = int((row > row[j]).sum())
        same = page == page[i]
        rank_same = int((row[same] > row[j]).sum())
        r["all1"].append(rank_all < 1); r["all5"].append(rank_all < 5)
        r["same1"].append(rank_same < 1); r["same5"].append(rank_same < 5)
        r["gap"].append(kind == "gap")
    g = np.array(r.pop("gap"))
    out = {k: float(np.mean(v)) for k, v in r.items()}
    out.update({k + "_nogap": float(np.mean(np.array(v)[~g])) for k, v in r.items()})
    out["n_pairs"] = int(len(g))
    out["n_gap"] = int(g.sum())
    return out


def greedy_path(L: np.ndarray) -> list[int]:
    """Open path maximising the sum of L: NN from every start, then Or-opt."""
    n = len(L)
    if n <= 2:
        return list(np.argsort(-L.sum(1))) if n == 2 and L[1, 0] > L[0, 1] else list(range(n))
    W = np.clip(np.where(np.isfinite(L), L, -1e4), -50, None)

    def score(p):
        return float(sum(W[a, b] for a, b in zip(p, p[1:])))

    best, bs = None, -np.inf
    for s in range(n):
        p, used = [s], {s}
        while len(p) < n:
            row = W[p[-1]].copy()
            row[list(used)] = -np.inf
            nx = int(np.argmax(row))
            p.append(nx); used.add(nx)
        sc = score(p)
        if sc > bs:
            best, bs = p, sc
    improved = True
    while improved:
        improved = False
        for seg in (1, 2, 3):
            for i in range(n - seg + 1):
                part, rest = best[i:i + seg], best[:i] + best[i + seg:]
                for k in range(len(rest) + 1):
                    if k == i:
                        continue
                    cand = rest[:k] + part + rest[k:]
                    sc = score(cand)
                    if sc > bs + 1e-9:
                        best, bs, improved = cand, sc, True
                        break
                if improved:
                    break
            if improved:
                break
    return best


def single(L: np.ndarray, ids: list[str], gt: GroundTruth, method: str) -> dict:
    pos = {p: k for k, p in enumerate(ids)}
    if method == "greedy":
        def solve(page_ids):
            idx = np.array([pos[p] for p in page_ids])
            path = greedy_path(L[np.ix_(idx, idx)])
            return [page_ids[k] for k in path]
        r = single_page(gt, solve)
    else:
        from ..global_solve import Compat, Settings, single_page_eval
        Lf = np.where(np.isfinite(L), L, -1e4)
        r = single_page_eval(gt, ids, Compat.from_dense(Lf, False), Settings(method="tsp", time_limit=5.0))
    acc = np.array(list(r.pop("per_page").values()))
    boot = np.random.default_rng(0).choice(acc, (5000, len(acc))).mean(1)
    r["ci95"] = [round(float(np.percentile(boot, 2.5)) * 100, 2), round(float(np.percentile(boot, 97.5)) * 100, 2)]
    r["per_page"] = [round(float(x), 4) for x in acc]
    return {k: (round(v * 100, 2) if k in ("mean", "sd") else v) for k, v in r.items()}


def review_budget(joins, pairs, page_last, page_first, targets=(0.99, 0.999)) -> dict:
    """Share of the solution's joins a reviewer must check, lowest confidence
    first, so that the unchecked joins reach each precision target. Joins from the
    last strip of a page to the first of another are neutral and left out."""
    j = [(a, b, c) for a, b, c in joins if not (a in page_last and b in page_first)]
    j.sort(key=lambda x: x[2])
    ok = np.array([(a, b) in pairs for a, b, _ in j], bool)
    n = len(ok)
    out = {"joins": n, "precision": float(ok.mean()) if n else 1.0}
    suffix_ok = np.cumsum(ok[::-1])[::-1]                       # correct among joins k..n-1
    for t in targets:
        share = 1.0
        for k in range(n + 1):
            rest = n - k
            if rest == 0 or suffix_ok[k] / rest >= t:
                share = k / n
                break
        out[f"review_for_{t}"] = round(share, 4)
    return out


def calibration_report(L: np.ndarray, ids: list[str], gt: GroundTruth) -> dict:
    """Reliability of sigmoid(L) over all ordered pairs and over each row's top-5."""
    from .calibrate import reliability
    pos = {p: k for k, p in enumerate(ids)}
    Y = np.zeros(L.shape, bool)
    for a, b in true_pairs(gt):
        Y[pos[a], pos[b]] = True
    off = ~np.eye(len(L), dtype=bool)
    P = 1 / (1 + np.exp(-np.clip(np.where(np.isfinite(L), L, -50), -50, 50)))
    top = np.zeros_like(Y)
    k = np.argsort(-np.where(off, L, -np.inf), axis=1)[:, :5]
    top[np.arange(len(L))[:, None], k] = True
    return {"all_pairs": reliability(P[off], Y[off]), "top5_per_row": reliability(P[top], Y[top])}


def mixed(L: np.ndarray, ids: list[str], gt: GroundTruth) -> dict:
    """Whole pile at once (global_solve TSP over all strips, every join kept), with
    the review budget from its per-join confidences."""
    from ..evaluate import evaluate
    from ..global_solve import NEG, Settings, global_solve
    Lf = np.where(np.isfinite(L), L, -1e4)
    sol = global_solve(ids, Lf, False, Settings(method="tsp", break_logodds=NEG, time_limit=60.0), mixed=True)
    ev = evaluate(gt, sol, set(ids))
    out = {k: ev[k] for k in ("neighbor_accuracy", "literature_accuracy", "join_precision") if k in ev}
    pages = page_instances(gt)
    last, first = {t[-1] for t in pages.values()}, {t[0] for t in pages.values()}
    pos = {p: k for k, p in enumerate(ids)}
    out["review_solver_conf"] = review_budget(sol.joins, true_pairs(gt), last, first)
    by_L = [(a, b, float(Lf[pos[a], pos[b]])) for a, b, _ in sol.joins]
    out["review"] = review_budget(by_L, true_pairs(gt), last, first)
    return out


def flips_eval(L: np.ndarray, ids: list[str], gt: GroundTruth, do_mixed: bool) -> dict:
    """Orientation unknown: L over 2n views. Single page: GTSP per page (global_solve);
    the page may come out upside down as a whole, which is still a correct
    reconstruction, so a page scores the better of its order and the reverse
    (orientation is scored separately by strict/flip accuracy in the mixed run)."""
    from ..benchmark import order_accuracy
    from ..evaluate import evaluate
    from ..global_solve import NEG, Compat, Settings, global_solve, order_nodes
    Lf = np.where(np.isfinite(L), L, -1e4)
    C = Compat.from_dense(Lf, True)
    pos = {p: k for k, p in enumerate(ids)}
    accs, flip_ok = [], []
    for page_id, truth in page_instances(gt).items():
        pieces = np.array(sorted(pos[p] for p in truth))
        nodes = np.sort(np.concatenate([2 * pieces, 2 * pieces + 1]))
        sub = Compat.from_dense(C.sub(nodes), True)
        chain = order_nodes(sub, Settings(method="tsp", time_limit=5.0), mixed=False)[0]
        order = [ids[nodes[v] // 2] for v in chain]
        accs.append(max(order_accuracy(order, truth), order_accuracy(order[::-1], truth)))
    acc = np.array(accs)
    boot = np.random.default_rng(0).choice(acc, (5000, len(acc))).mean(1)
    out = {"single_gtsp": {"mean": round(acc.mean() * 100, 2), "sd": round(acc.std() * 100, 2),
                           "ci95": [round(float(np.percentile(boot, q)) * 100, 2) for q in (2.5, 97.5)],
                           "perfect_pages": float((acc == 1).mean()), "n_pages": len(acc)},
           "per_page": [round(float(x), 4) for x in acc]}
    if do_mixed:
        sol = global_solve(ids, C, True, Settings(method="tsp", break_logodds=NEG, time_limit=60.0), mixed=True)
        ev = evaluate(gt, sol, set(ids))
        out["mixed_gtsp"] = {k: ev[k] for k in ("neighbor_accuracy", "strict_neighbor_acc", "flip_accuracy",
                                                 "literature_accuracy", "join_precision") if k in ev}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("compat", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-tsp", action="store_true")
    ap.add_argument("--mixed", action="store_true", help="also solve the whole pile at once")
    a = ap.parse_args()
    gt = GroundTruth.load(a.dataset / "ground_truth.json")
    res = {"dataset": str(a.dataset), "published": PUBLISHED.get(a.dataset.name, {}), "rows": {}}
    for path in a.compat:
        z = np.load(path)
        ids = [str(x) for x in z["ids"]]
        if len(z["L"]) == 2 * len(ids):
            res["rows"][f"{path.stem}:views"] = row = flips_eval(z["L"].astype(np.float64), ids, gt, a.mixed)
            print(path.stem, json.dumps({k: v for k, v in row.items() if k != "per_page"}), flush=True)
            continue
        for name, L in variants(z).items():
            row = {"standalone": standalone(L, ids, gt), "single_greedy": single(L, ids, gt, "greedy")}
            if not a.no_tsp:
                try:
                    row["single_tsp"] = single(L, ids, gt, "tsp")
                except Exception as e:     # elkai / ortools missing
                    row["single_tsp"] = f"unavailable: {type(e).__name__}: {e}"
            row["calibration"] = calibration_report(L, ids, gt)
            if a.mixed:
                try:
                    row["mixed_tsp"] = mixed(L, ids, gt)
                except Exception as e:
                    row["mixed_tsp"] = f"failed: {type(e).__name__}: {e}"
            key = f"{path.stem}:{name}"
            res["rows"][key] = row
            st, sg = row["standalone"], row["single_greedy"]
            print(f"{key:40s} same@1 {st['same1']:.3f} same@5 {st['same5']:.3f} all@1 {st['all1']:.3f} "
                  f"all@5 {st['all5']:.3f} sk-all@1 {st['sinkhorn_all1']:.3f} | single greedy {sg['mean']:.2f} ± {sg['sd']:.2f}"
                  + (f" | tsp {row['single_tsp']['mean']:.2f} ± {row['single_tsp']['sd']:.2f}"
                     if isinstance(row.get("single_tsp"), dict) else "")
                  + (f" {row['single_tsp']['ci95']}" if isinstance(row.get("single_tsp"), dict) else "")
                  + f" | ECE top5 {row['calibration']['top5_per_row']['ece']:.4f}"
                  + (f" | mixed {row['mixed_tsp']}" if "mixed_tsp" in row else ""), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

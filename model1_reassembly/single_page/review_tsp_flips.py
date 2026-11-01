"""Review check: does the LKH Noon-Bean GTSP (unknown orientation) in
global_solve.tsp_paths actually beat greedy, or does the safety net silently
return the greedy path? (runs/global_solve/flips.log shows tsp == greedy to
every digit.) Small synthetic pages, CPU only, a few seconds per solve.

    uv run --with elkai python model1_reassembly/single_page/review_tsp_flips.py
"""
import json
import time
from pathlib import Path

import numpy as np

from strip import global_solve as G


def noon_bean_raw(L, time_limit=3.0, seed=0):
    """tsp_paths' flips branch without the greedy safety net."""
    m = len(L)
    C, forbid = G._int_costs(L, None)
    M = forbid * 2
    A = np.zeros((m + 1, m + 1), np.int64)
    other = np.arange(m) ^ 1
    A[:m, :m] = C[other] + M
    A[np.arange(m), other] = 0
    A[np.arange(m), np.arange(m)] = 0
    A[:m, m] = M
    A[m, :m] = M
    tour = G._lkh(A, time_limit, seed)
    s = tour.index(m)
    seq = tour[s + 1:] + tour[:s]
    seen, path = set(), []
    for v in seq:
        if v // 2 not in seen:
            seen.add(v // 2)
            path.append(v)
    return path, seq


def true_path(gt, ids, n_views):
    # truth over views: upright view of each piece in page order
    page = list(gt.pages.values())[0]
    pos = {p: k for k, p in enumerate(ids)}
    return [2 * pos[s] + int(gt.pieces[s].flipped) for s in page.strip_ids if s is not None]


def main():
    out = []
    for p_top1 in (0.8, 0.9, 0.95):
        for seed in range(3):
            ids, comp, gt, orient = G.synthetic_compat([30], p_top1, tail="geometric", seed=seed,
                                                       flip_prob=0.5, orient_strength=0.0)
            L = comp.dense.astype(np.float64)
            t = time.time()
            raw, seq = noon_bean_raw(L, 3.0, seed)
            t_lkh = time.time() - t
            g = G.join_all(G.Compat.from_dense(L, True), G.greedy_dense(G.Compat.from_dense(L, True), G.NEG))
            tp = true_path(gt, ids, len(L))
            # is the raw LKH tour even a valid cluster tour (each piece entered once, via v then v^1)?
            entries = sum(1 for a, b in zip(seq, seq[1:]) if a // 2 != b // 2) + 1
            valid = len(raw) == len(L) // 2
            row = {"p_top1": p_top1, "seed": seed, "n_pieces": len(L) // 2,
                   "value_lkh_raw": G.path_value_of(L, raw), "value_greedy": G.path_value_of(L, g),
                   "value_truth_upright": G.path_value_of(L, tp),
                   "value_truth_mirror": G.path_value_of(L, [v ^ 1 for v in reversed(tp)]),
                   "lkh_valid_cluster_tour": valid, "cluster_entries": entries,
                   "safety_net_would_fire": G.path_value_of(L, g) > G.path_value_of(L, raw) + 1e-6,
                   "lkh_seconds": round(t_lkh, 2)}
            print(json.dumps(row), flush=True)
            out.append(row)
    Path("runs/review").mkdir(parents=True, exist_ok=True)
    Path("runs/review/tsp_flips.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

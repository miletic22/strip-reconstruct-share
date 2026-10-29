"""Assemble strips into pages from join probabilities.

1. P[i, j]: probability that view j sits directly below view i (trained model).
2. Greedy path cover: take joins from most to least probable, keeping each
   piece in one orientation, each view with at most one neighbour above and
   below, and no cycles. Stop below a probability threshold.
3. Turn each chain the right way up by summing per-strip orientation evidence
   over the whole chain.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np

from .contract import Solution, load_manifest
from .features import NAMES, make_views, pair_features, same_piece
from .pieces import Piece, load_dataset


def allows_flips(manifest: dict) -> bool:
    return bool(manifest.get("scenario", {}).get("flips_possible", True))


def join_probabilities(model, F: np.ndarray, columns: list[str] | None = None) -> np.ndarray:
    n = F.shape[0]
    cols = [NAMES.index(c) for c in (columns or NAMES)]
    p = model.predict_proba(F.reshape(n * n, -1)[:, cols])[:, 1].reshape(n, n)
    p[same_piece(n)] = 0.0
    return p


def sinkhorn(P: np.ndarray, end_mass: float = 0.05, iters: int = 30) -> np.ndarray:
    """Balance P so each view's successors and predecessors sum to at most one.

    A slack column (no successor: bottom of a page) and slack row (no
    predecessor: top of a page) absorb the remaining mass. The result reads as
    "how much j is i's best explanation, relative to i's and j's alternatives",
    which matters more than absolute scores when 1 pair in thousands is real.
    """
    n = P.shape[0]
    K = np.zeros((n + 1, n + 1))
    K[:n, :n] = P
    K[:n, n] = end_mass
    K[n, :n] = end_mass
    K[n, n] = 1e-9
    for _ in range(iters):
        K[:n] /= K[:n].sum(axis=1, keepdims=True) + 1e-12
        K[:, :n] /= K[:, :n].sum(axis=0, keepdims=True) + 1e-12
    return K[:n, :n]


class _Chains:
    def __init__(self, n_pieces: int):
        self.parent = list(range(n_pieces))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[ra] = rb
        return True


ORIENT_GATE = 2.0   # log-odds; views this confidently upside down may not be joined


def assemble(views: list[Piece], P: np.ndarray, threshold: float = 0.3,
             allow_flips: bool = True, orient_gate: float | None = None) -> Solution:
    """Greedy path cover. With allow_flips=False (the scenario rules out pieces
    scanned upside down) only the as-scanned view of each piece is used.

    Joining a piece commits it to one orientation, so a wrong join can drag a
    piece upside down. Views whose orientation score says "upside down" with
    log-odds beyond `orient_gate` are excluded; the same contact remains
    available through the mirrored, upright pair of views."""
    n_views = len(views)
    n_pieces = n_views // 2
    P = P.copy()
    if not allow_flips:
        P[1::2, :] = -np.inf
        P[:, 1::2] = -np.inf
    gate = ORIENT_GATE if orient_gate is None else orient_gate
    wrong_way = np.array([v.orient_score < -gate for v in views])
    P[wrong_way, :] = -np.inf
    P[:, wrong_way] = -np.inf
    orient = np.full(n_pieces, -1)           # chosen view index per piece, -1 = undecided
    below = np.full(n_views, -1)
    above = np.full(n_views, -1)
    chains = _Chains(n_pieces)
    joins = []

    flat = np.argsort(P, axis=None)[::-1]
    for idx in flat:
        i, j = divmod(int(idx), n_views)
        p = P[i, j]
        if p < threshold:
            break
        pi, pj = i // 2, j // 2
        if below[i] >= 0 or above[j] >= 0:
            continue
        if orient[pi] not in (-1, i) or orient[pj] not in (-1, j):
            continue
        if chains.find(pi) == chains.find(pj):
            continue
        # A piece in a chain is committed to one view, and its other view is free;
        # make sure neither piece is already joined through its other view.
        oi, oj = i ^ 1, j ^ 1
        if above[oi] >= 0 or below[oi] >= 0 or above[oj] >= 0 or below[oj] >= 0:
            continue
        chains.union(pi, pj)
        below[i], above[j] = j, i
        orient[pi], orient[pj] = i, j
        joins.append((i, j, float(p)))

    # Unjoined pieces: take the view that looks more upright
    for k in range(n_pieces):
        if orient[k] < 0:
            better_upright = views[2 * k].orient_score >= views[2 * k + 1].orient_score
            orient[k] = 2 * k if better_upright or not allow_flips else 2 * k + 1

    out_chains, flipped = [], []
    for k in range(n_pieces):
        v = orient[k]
        if above[v] >= 0:
            continue
        chain = [v]
        while below[chain[-1]] >= 0:
            chain.append(below[chain[-1]])
        if allow_flips and sum(views[c].orient_score for c in chain) < 0:
            chain = [c ^ 1 for c in reversed(chain)]
        out_chains.append([views[c].id for c in chain])
        flipped += [views[c].id for c in chain if views[c].flipped]

    id_join = []
    for i, j, p in joins:
        id_join.append((views[i].id, views[j].id, p))
    # Joins were recorded in whichever orientation they were found; report them
    # in the final orientation so they line up with the chains.
    order = {pid: (ci, k) for ci, c in enumerate(out_chains) for k, pid in enumerate(c)}
    id_join = [(a, b, p) if order[a][1] < order[b][1] else (b, a, p) for a, b, p in id_join]
    return Solution(chains=out_chains, flipped=flipped, joins=id_join)


def solve(dataset: Path, model_path: Path, threshold: float, workers: int = 8,
          columns: list[str] | None = None, verbose: bool = True) -> Solution:
    t0 = time.time()
    pieces = load_dataset(dataset, load_manifest(dataset), workers)
    views = make_views(pieces)
    t1 = time.time()
    F = pair_features(views)
    t2 = time.time()
    bundle = joblib.load(model_path)
    P = join_probabilities(bundle["model"], F, columns or bundle["columns"])
    sol = assemble(views, P, threshold, allows_flips(load_manifest(dataset)))
    if verbose:
        print(f"{len(pieces)} pieces: extract {t1 - t0:.1f}s, features {t2 - t1:.1f}s, "
              f"score+assemble {time.time() - t2:.1f}s, {len(sol.chains)} chains")
    return sol


def main() -> None:
    ap = argparse.ArgumentParser(description="Reconstruct pages from a dataset's pieces")
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", type=Path, default=Path("models/joins.joblib"))
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    solve(args.dataset, args.model, args.threshold, args.workers).save(args.out)


if __name__ == "__main__":
    main()

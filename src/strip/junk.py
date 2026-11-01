"""Junk rejection: pieces that belong to no page (distractors in the bag).

Junk (cross-cut confetti, envelope or coloured-paper strips) has no true
neighbour, so both its best incoming and best outgoing log-odds are low. On its
own that cue does not work: blank margin strips (about a fifth of a real bag)
and short torn fragments have no confident join either (measured on the dev
set: at 1% of real pieces flagged it catches no junk). Two cues that do:

    chroma      (max - min) / max of the piece's paper tint: kraft and coloured
                paper are far more saturated than any office paper (dev: real
                pieces <= 0.16, kraft >= 0.45, most coloured ~0.4)
    short+low   a piece shorter than tau_len px whose best join (incoming or
                outgoing, any orientation) is below tau_conf: cross-cut confetti
                (15-50 mm long), at the price of the shortest real fragments
    flag        chroma > tau_chroma  or  (length < tau_len and conf < tau_conf)

Flagged pieces are taken out before solving and returned as one-piece chains,
so neither the solver nor page grouping can join them. Thresholds are tuned on a
damaged DEVELOPMENT set simulated from training-side pages
(model1_reassembly/solver_studies/junk_tune.py), never on the test set.
"""

from __future__ import annotations

import numpy as np

from .contract import Solution


def piece_scores(L: np.ndarray, flips: bool) -> np.ndarray:
    """Best incoming or outgoing calibrated log-odds per piece (max over its views)."""
    M = np.array(L, np.float64)
    np.fill_diagonal(M, -np.inf)
    m = len(M)
    if flips:
        k = np.arange(m)
        M[k, k ^ 1] = -np.inf
    best = np.maximum(M.max(1), M.max(0))
    if flips:
        best = np.maximum(best[0::2], best[1::2])
    return best


def chroma(tint: np.ndarray) -> np.ndarray:
    t = np.asarray(tint, np.float64)[:, :3]
    return (t.max(1) - t.min(1)) / np.maximum(t.max(1), 1.0)


def flag(L: np.ndarray, flips: bool, tint: np.ndarray, length: np.ndarray | None, rule: dict) -> np.ndarray:
    f = chroma(tint) > rule["tau_chroma"]
    if length is not None and rule.get("tau_len"):
        f |= (np.asarray(length) < rule["tau_len"]) & (piece_scores(L, flips) < rule["tau_conf"])
    return f


def subset(L: np.ndarray, keep: np.ndarray, flips: bool) -> np.ndarray:
    nodes = np.sort(np.concatenate([2 * keep, 2 * keep + 1])) if flips else keep
    return L[np.ix_(nodes, nodes)]


def with_singletons(sol: Solution, ids_out: list[str]) -> Solution:
    return Solution(chains=[list(c) for c in sol.chains] + [[p] for p in ids_out], flipped=list(sol.flipped),
                    joins=list(sol.joins))

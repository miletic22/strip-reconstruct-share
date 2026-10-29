"""Stage 2: rescore the best candidate joins with text evidence.

Stage 1 scores every pair of views from pixels and layout; that is cheap and
dense. Stage 2 takes only each view's top-k successors and predecessors from
stage 1 (the candidates), adds language-model evidence for them, and rescores
them with a second model. Everything outside the candidates gets probability 0,
so the expensive work grows with n·k, not n².

Stage-2 features per candidate (i above j):
  p1, logit1       stage-1 probability
  rank_row/col     rank of j among i's successors, of i among j's predecessors
  sink             Sinkhorn-balanced stage-1 score
  lm_pmi, lm_tok   PMI of j's first complete line given i's last (nan if no text)
  lm_has           1 if the LM could be applied
"""

from __future__ import annotations

import numpy as np

from .lm import LineScorer, usable
from .ocr import PieceText
from .pieces import Piece

NAMES2 = ["p1", "logit1", "rank_row", "rank_col", "sink", "lm_pmi", "lm_tok", "lm_has"]


def candidates(P: np.ndarray, k: int) -> np.ndarray:
    """Pairs (i, j) where j is in i's top k or i is in j's top k."""
    n = P.shape[0]
    rows = np.argsort(-P, axis=1)[:, :k]
    cols = np.argsort(-P, axis=0)[:k, :]
    pairs = {(i, int(j)) for i in range(n) for j in rows[i]}
    pairs |= {(int(i), j) for j in range(n) for i in cols[:, j]}
    pairs = {(i, j) for i, j in pairs if i // 2 != j // 2}
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def readable_view(views: list[Piece], piece: int) -> int:
    a, b = 2 * piece, 2 * piece + 1
    return a if views[a].orient_score >= views[b].orient_score else b


def text_pair(views: list[Piece], texts: list[tuple[PieceText, PieceText]], i: int, j: int):
    """(last line above the cut, first line below) when both views are readable
    or both are the mirror of readable; None otherwise."""
    pi, pj = i // 2, j // 2
    ri, rj = readable_view(views, pi), readable_view(views, pj)
    if i == ri and j == rj:
        upper, lower = pi, pj
    elif i == ri ^ 1 and j == rj ^ 1:
        upper, lower = pj, pi          # mirror of the readable join
    else:
        return None
    tu = texts[upper][readable_view(views, upper) % 2]
    tl = texts[lower][readable_view(views, lower) % 2]
    if not tu.lines or not tl.lines or not usable(tu.lines[-1]) or not usable(tl.lines[0]):
        return None
    return tu.lines[-1], tl.lines[0]


def stage2_features(P1: np.ndarray, S: np.ndarray, cand: np.ndarray, views, texts,
                    scorer: LineScorer | None) -> np.ndarray:
    n = P1.shape[0]
    rank_row = np.argsort(np.argsort(-P1, axis=1), axis=1)
    rank_col = np.argsort(np.argsort(-P1, axis=0), axis=0)
    i, j = cand[:, 0], cand[:, 1]
    p = np.clip(P1[i, j], 1e-6, 1 - 1e-6)
    X = np.full((len(cand), len(NAMES2)), np.nan, np.float32)
    X[:, 0] = p
    X[:, 1] = np.log(p / (1 - p))
    X[:, 2] = rank_row[i, j]
    X[:, 3] = rank_col[i, j]
    X[:, 4] = S[i, j]
    X[:, 7] = 0
    if scorer is not None:
        pairs, where = [], []
        for k, (a, b) in enumerate(cand):
            tp = text_pair(views, texts, int(a), int(b))
            if tp is not None:
                pairs.append(tp)
                where.append(k)
        if pairs:
            # Many candidates share the same text pair (mirrors); score each once
            uniq = sorted(set(pairs))
            scores = dict(zip(uniq, scorer.pmi(uniq)))
            for k, tp in zip(where, pairs):
                X[k, 5:7] = scores[tp]
                X[k, 7] = 1
    return X


def scatter(n: int, cand: np.ndarray, p: np.ndarray) -> np.ndarray:
    P = np.zeros((n, n), np.float32)
    P[cand[:, 0], cand[:, 1]] = p
    return P

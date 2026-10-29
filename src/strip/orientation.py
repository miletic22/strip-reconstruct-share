"""Which way up is each piece? A small classifier over script-independent cues.

Per piece, comparing the as-scanned reading (0) with the 180° reading (1):
  flu_diff     LM fluency of OCR text, 0 minus 1 (nats/char). Upside-down text
               OCRs to gibberish in any script.
  has0, has1   whether each reading produced enough letters to judge
  read_diff    Tesseract readability, 0 minus 1, scaled by their sum
  glyph        ascender-vs-descender score (good for English, unreliable for
               Serbian Cyrillic, whose lowercase has more descenders)
The output is log-odds that the piece is upright as scanned; it replaces the
glyph score on both views, so summing over an assembled chain combines the
evidence of every strip on the page.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .lm import LineScorer
from .ocr import PieceText
from .pieces import Piece

NAMES = ["flu_diff", "has0", "has1", "read_diff", "glyph"]


def orientation_features(pieces: list[Piece], texts: list[tuple[PieceText, PieceText]],
                         scorer: LineScorer | None) -> np.ndarray:
    X = np.full((len(pieces), len(NAMES)), np.nan, np.float32)
    if scorer is not None:
        f0 = scorer.fluency([a.text for a, _ in texts])
        f1 = scorer.fluency([b.text for _, b in texts])
        X[:, 0] = np.nan_to_num(f0, nan=-6.0) - np.nan_to_num(f1, nan=-6.0)
        X[:, 1], X[:, 2] = ~np.isnan(f0), ~np.isnan(f1)
    r0 = np.array([a.readability for a, _ in texts], np.float32)
    r1 = np.array([b.readability for _, b in texts], np.float32)
    X[:, 3] = (r0 - r1) / (r0 + r1 + 1.0)
    X[:, 4] = [p.orient_score for p in pieces]
    return X


def fit(X: np.ndarray, flipped: np.ndarray) -> HistGradientBoostingClassifier:
    """Labels: 1 = upright as scanned."""
    return HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=15, random_state=0).fit(X, ~flipped)


def apply(model, X: np.ndarray, views: list[Piece]) -> np.ndarray:
    """Set each view's orient_score to the log-odds that it is the upright one."""
    p = np.clip(model.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
    logit = np.log(p / (1 - p))
    for k, s in enumerate(logit):
        views[2 * k].orient_score = float(s)
        views[2 * k + 1].orient_score = float(-s)
    return logit

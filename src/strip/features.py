"""Pairwise evidence that view j sits directly below view i.

Each piece appears twice, as scanned and turned 180° (see pieces.rotated), so
view k is piece k // 2 in orientation k % 2. A pair (i, j) of views is a
"geometric join" if the two strips meet edge to edge with i above j. A join
and its mirror (rot j above rot i) are the same physical contact, so both
count as positive; which way up the page is gets decided per assembled chain.

Features, computed densely for every ordered pair of views:
  ncc            best cosine similarity of i's bottom ink band and j's top band,
                 over small horizontal shifts (strokes continuing across the cut)
  ncc_words      the same at word scale: which columns hold letters near the edge
  words_i/_j     how much of the edge line is covered by letters
  shift          |best shift| in pixels
  ink_i, ink_j   ink in those bands (both near 0 means the pixels say nothing)
  width_diff     page width difference
  tint_diff      paper colour difference
  pitch_resid    distance of the line gap across the cut from a whole number of
                 line pitches (0 = the text rhythm continues)
  pitch_k        that whole number
  xh_diff        x-height difference (same font size)
  margin_diff    left text margin difference
  rough_i, rough_j  straightness of the joining edges (page edges are straight)
"""

from __future__ import annotations

import numpy as np

from .contract import GroundTruth
from .pieces import Piece, rotated

NAMES = ["ncc", "shift", "ink_i", "ink_j", "width_diff", "tint_diff", "pitch_resid",
         "pitch_k", "xh_diff", "margin_diff", "rough_i", "rough_j",
         "ncc_words", "words_i", "words_j"]
FINE_WEIGHTS = np.array([1.0, 0.8, 0.6, 0.4], np.float32)
WORD_ROWS, WORD_SMOOTH = 14, 9
FINE_HIGHPASS, WORD_HIGHPASS = 15, 81
MAX_SHIFT = 4
END_COLS = 12


def make_views(pieces: list[Piece]) -> list[Piece]:
    views = []
    for p in pieces:
        views += [p, rotated(p)]
    return views


def _band_profile(v: Piece, side: str, width: int) -> np.ndarray:
    """Stroke-level profile: ink just inside the edge, column by column."""
    band = v.edge_band(side, len(FINE_WEIGHTS), skip=1)
    prof = (FINE_WEIGHTS[:, None] * band).sum(axis=0) / FINE_WEIGHTS.sum()
    return _finish(prof, width, FINE_HIGHPASS)


def _word_profile(v: Piece, side: str, width: int) -> np.ndarray:
    """Word-level profile: which columns hold letters in the line nearest the edge.

    A cut through a line leaves letter tops on one strip and bottoms on the
    other; individual strokes may be lost to tearing, but the words and the
    gaps between them stay in the same columns on both sides.
    """
    band = v.edge_band(side, WORD_ROWS, skip=1)  # word scale tolerates a lost stroke row
    w = np.linspace(1.0, 0.3, WORD_ROWS, dtype=np.float32)
    prof = (w[:, None] * (band > 0.4)).sum(axis=0) / w.sum()
    prof = np.convolve(prof, np.ones(WORD_SMOOTH, np.float32) / WORD_SMOOTH, mode="same")
    return _finish(prof, width, WORD_HIGHPASS)


def _box(x: np.ndarray, k: int) -> np.ndarray:
    return np.convolve(x, np.ones(k, np.float32) / k, mode="same")


def _finish(prof: np.ndarray, width: int, highpass: int) -> np.ndarray:
    """Remove edge residue and corners, then high-pass: a dense line of text or a
    ruled line covers most columns of any strip, so only the deviations from
    the local average say *which* line it is."""
    prof = np.clip(prof - np.median(prof) - 0.05, 0, None)   # drop the uniform edge residue
    prof[:END_COLS] = prof[-END_COLS:] = 0                    # strip corners show backing
    prof = prof - _box(prof, highpass)
    out = np.zeros(width, np.float32)
    out[:prof.size] = prof
    return out


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-3)


def _best_cosine(bot: np.ndarray, top: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Max over horizontal shifts of cosine(bottom profile of i, top profile of j).
    `bot` and `top` must already be unit rows (see _unit)."""
    best = np.full((len(bot), len(top)), -1.0, np.float32)
    shift = np.zeros_like(best)
    for s in range(-MAX_SHIFT, MAX_SHIFT + 1):
        sim = bot @ np.roll(top, s, axis=1).T
        better = sim > best
        best[better], shift[better] = sim[better], abs(s)
    return best, shift


def _layout(v: Piece) -> tuple[float, float, float, float]:
    """(gap above first line, gap below last line, pitch, x-height) from complete lines."""
    t, b = float(np.median(v.top)), float(np.median(v.bottom))
    full = [ln for ln in v.lines if ln.top > t + 2 and ln.bottom < b - 2 and ln.bottom - ln.top >= 6]
    if not full:
        return (np.nan,) * 4
    centers = np.array([ln.center for ln in full])
    pitch = float(np.median(np.diff(centers))) if len(centers) > 1 else np.nan
    xh = float(np.median([ln.core_bottom - ln.core_top for ln in full]))
    return centers[0] - t, b - centers[-1], pitch, xh


class PairFeaturizer:
    """Per-view descriptors computed once; pair features produced in row blocks,
    so a large dataset never needs all n² × features in memory at once."""

    def __init__(self, views: list[Piece]):
        width = max(v.width for v in views)
        bot = np.stack([_band_profile(v, "bottom", width) for v in views])
        top = np.stack([_band_profile(v, "top", width) for v in views])
        wbot = np.stack([_word_profile(v, "bottom", width) for v in views])
        wtop = np.stack([_word_profile(v, "top", width) for v in views])
        self.ink_b, self.ink_t = np.abs(bot).mean(axis=1), np.abs(top).mean(axis=1)
        self.words_b, self.words_t = np.abs(wbot).mean(axis=1), np.abs(wtop).mean(axis=1)
        self.bot, self.top, self.wbot, self.wtop = _unit(bot), _unit(top), _unit(wbot), _unit(wtop)
        self.widths = np.array([v.width for v in views], np.float32)
        self.tints = np.stack([v.tint for v in views]).astype(np.float32)
        self.lay = np.array([_layout(v) for v in views], np.float32)  # first_gap, last_gap, pitch, xh
        self.margins = np.array([v.left_margin for v in views], np.float32)
        self.rough_b = np.array([v.bottom_roughness for v in views], np.float32)
        self.rough_t = np.array([v.top_roughness for v in views], np.float32)
        self.n = len(views)

    def block(self, rows: np.ndarray) -> np.ndarray:
        """Features [len(rows), n, len(NAMES)] for each view in `rows` above every view."""
        best, shift = _best_cosine(self.bot[rows], self.top)
        words, _ = _best_cosine(self.wbot[rows], self.wtop)
        lay = self.lay
        gap = lay[rows, 1][:, None] + lay[:, 0][None, :]
        pi, pj = lay[rows, 2][:, None], lay[:, 2][None, :]
        pitch = np.where(np.isnan(pi), pj, np.where(np.isnan(pj), pi, (pi + pj) / 2))
        ratio = gap / pitch
        k = np.round(ratio)

        F = np.empty((len(rows), self.n, len(NAMES)), np.float32)
        F[..., 0] = best
        F[..., 1] = shift
        F[..., 2] = self.ink_b[rows, None]
        F[..., 3] = self.ink_t[None, :]
        F[..., 4] = np.abs(self.widths[rows, None] - self.widths[None, :])
        F[..., 5] = np.linalg.norm(self.tints[rows, None, :] - self.tints[None, :, :], axis=2)
        F[..., 6] = np.abs(ratio - k)
        F[..., 7] = np.clip(k, 0, 8)
        F[..., 8] = np.abs(lay[rows, 3][:, None] - lay[:, 3][None, :])
        F[..., 9] = np.abs(self.margins[rows, None] - self.margins[None, :])
        F[..., 10] = self.rough_b[rows, None]
        F[..., 11] = self.rough_t[None, :]
        F[..., 12] = words
        F[..., 13] = self.words_b[rows, None]
        F[..., 14] = self.words_t[None, :]
        return F


def pair_features(views: list[Piece]) -> np.ndarray:
    """Array [n_views, n_views, len(NAMES)] of features for i above j."""
    return PairFeaturizer(views).block(np.arange(len(views)))


def same_piece(n_views: int) -> np.ndarray:
    idx = np.arange(n_views) // 2
    return idx[:, None] == idx[None, :]


def join_labels(views: list[Piece], gt: GroundTruth) -> np.ndarray:
    """1 where view i directly above view j is a true join (or its mirror)."""
    index = {(v.id, v.flipped): k for k, v in enumerate(views)}
    y = np.zeros((len(views), len(views)), np.int8)
    for page in gt.pages.values():
        present = [p for p in page.strip_ids if p is not None and (p, False) in index]
        for a, b in zip(present, present[1:]):
            fa, fb = gt.pieces[a].flipped, gt.pieces[b].flipped
            y[index[(a, fa)], index[(b, fb)]] = 1           # upright page
            y[index[(b, not fb)], index[(a, not fa)]] = 1   # same contact, page upside down
    return y

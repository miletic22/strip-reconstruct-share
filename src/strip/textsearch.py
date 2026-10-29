"""Text-level verification and search over a proposed strip order.

The edge model and the global solver propose an order from pixels at the cuts.
This module reads the page that order produces and lets the text decide where
the pixels are unsure:

  compose(pieces, order)        page image of one chain
  read_lines(image)             OCR lines with boxes, and the strips each passes through
  TextScorer.text_score(chain)  sum over lines of LM log-prob / sum of characters
  TextScorer.band_delta(...)    the same, but only for a band of strips around the
                                joins a move changes (what local search uses)
  local_search(...)             moves accepted by  sum edge log-odds + lambda * text
  join_text_evidence(...)       per-join text confidence a reviewer can read

Conventions (as everywhere in the project): pieces are rotated 90 degrees
clockwise, so a chain runs top-to-bottom = the page's left-to-right order. To
read a chain, stack its strips and rotate back 90 degrees counter-clockwise.
Nodes are piece indices, or with flips views (node v = piece v // 2, turned
180 degrees when v % 2 == 1), the same as global_solve.

Why bands, not the whole page. Tesseract needs about 1.5 s per A4 page; a local
move changes the text only near the joins it adds or removes. A band is the run
of strips from about `band_px` left of the first changed join to `band_px`
right of the last one, so it holds whole words on both sides of every changed
seam (narrow windows of 2-3 strips OCR badly: word fragments at both edges). Bands
are cached by their node tuple, so re-evaluating a move or an equivalent band in
another order costs nothing. The text change of a move is

    delta = (f_new - f_old) * (n_new + n_old) / 2

with f = total log-prob / total characters over the lines of all affected bands
and n their character count, i.e. a per-character difference scaled back to
nats so lambda has a stable meaning across pages.
"""

from __future__ import annotations

import csv
import io
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .ocr import TESSDATA, normalize_script

# ----------------------------------------------------------------------------- pieces


def paper_gray(piece) -> np.ndarray:
    """Grayscale strip for reading from a pieces.Piece: 255 - ink, cropped across the
    strip to its paper (median cut edges), so neighbouring strips touch when stacked."""
    g = (255 - 255 * np.clip(piece.ink, 0, 1)).astype(np.uint8)
    t, b = int(np.ceil(np.median(piece.top))), int(np.floor(np.median(piece.bottom)))
    return np.ascontiguousarray(g[t:b]) if b - t > 8 else g


def edge_shift_fn(shift: np.ndarray, pieces: list[np.ndarray]):
    """shift_fn for compose from an edge model's per-pair shift matrix (deep.compat
    `shift`: v's column c + s faces u's column c, columns counted from the start of
    each strip). Checked on simulated Serbian strips against ink-profile alignment."""
    def fn(u: int, v: int) -> int:
        return pieces[v].shape[1] - pieces[u].shape[1] - int(shift[u, v])
    return fn


def view_image(pieces: list[np.ndarray], node: int, flips: bool) -> np.ndarray:
    """Grayscale image of one node (a piece, or a view of it when flips)."""
    if not flips:
        return pieces[node]
    img = pieces[node // 2]
    return img[::-1, ::-1] if node % 2 else img


def _profile(x: np.ndarray) -> np.ndarray:
    pr = cv2.GaussianBlur((255.0 - x.astype(np.float32)).sum(0)[None], (0, 0), 2.0)[0]
    return pr - pr.mean()


def _shift(a: np.ndarray, b: np.ndarray, max_shift: int, d: int = 0) -> int:
    """Lengthwise offset of b against a (both right-aligned at the page top): the
    shift that best matches their ink profiles along the strip (text lines run
    across every strip at the same heights), searched within max_shift of 0 (ends
    at the page top agree) and of d (ends at the page bottom agree: one strip lost
    a torn-off end). Keep max_shift below half a line pitch: text lines repeat."""
    pa, pb = _profile(a), _profile(b)
    if np.abs(pa).sum() < 1e3 or np.abs(pb).sum() < 1e3:
        return 0
    n = min(len(pa), len(pb))
    norm = float(np.linalg.norm(pa) * np.linalg.norm(pb)) + 1e-6
    best, arg = -np.inf, 0
    cands = sorted(set(range(-max_shift, max_shift + 1)) | set(range(d - max_shift, d + max_shift + 1)))
    for s in cands:
        if abs(s) >= n:
            continue
        lo, hi = max(0, s), min(n, n + s)
        v = float(np.dot(pa[lo:hi], pb[lo - s:hi - s])) / norm - 0.05 * min(abs(s), abs(s - d)) / max_shift
        if v > best:
            best, arg = v, s
    return arg


def compose(pieces: list[np.ndarray], order: list[int], flips: bool = False,
            align: int = 0, _shift_cache: dict | None = None,
            frame: tuple[int, int] | None = None, shift_fn=None) -> np.ndarray:
    """Page image (upright, uint8 grayscale) of one chain.

    pieces: grayscale strips as stored (rotated 90 degrees clockwise: rows across
    the strip, columns along it; paper 255, ink dark). Strips of different
    lengths are aligned at the end that was the top of the page (the last
    column), or, with align > 0, by the lengthwise shift (within `align` px of
    top-aligned or bottom-aligned) that best matches the ink profiles of
    neighbouring strips (see _shift).

    frame: (f0, f1) fixes the output rows to frame coordinates [f0, f1), where
    each strip's page-top end sits at its (mean-centred) cumulative shift; output
    row r is frame coordinate f1 - 1 - r. Bands with the same strips then share
    rows whatever their order.

    shift_fn(u, v): lengthwise shift of v below u in this function's convention
    (v's page-top end minus u's), e.g. from the edge model (see edge_shift_fn);
    used instead of the ink-profile search when given."""
    if not order:
        return np.full((10, 10), 255, np.uint8)
    imgs = [view_image(pieces, v, flips) for v in order]
    lens = [im.shape[1] for im in imgs]
    ends = [0]                     # column (in a common frame) of each strip's page-top end
    for (u, a), (v, b) in zip(zip(order, imgs), zip(order[1:], imgs[1:])):
        s = 0
        if shift_fn is not None:
            s = int(shift_fn(u, v))
        elif align:
            key = (u, v)
            if _shift_cache is not None and key in _shift_cache:
                s = _shift_cache[key]
            else:
                L = max(a.shape[1], b.shape[1])
                pa = np.pad(a, ((0, 0), (L - a.shape[1], 0)), constant_values=255)
                pb = np.pad(b, ((0, 0), (L - b.shape[1], 0)), constant_values=255)
                s = _shift(pa, pb, align, b.shape[1] - a.shape[1])
                if _shift_cache is not None:
                    _shift_cache[key] = s
        ends.append(ends[-1] + s)
    if frame is not None:
        mu = int(round(float(np.mean(ends))))
        ends = [e - mu for e in ends]
    starts = [e - l for e, l in zip(ends, lens)]
    lo = min(starts) if frame is None else frame[0]
    width = (max(ends) - lo) if frame is None else frame[1] - frame[0]
    out = np.full((sum(im.shape[0] for im in imgs), width), 255, np.uint8)
    r = 0
    for im, st in zip(imgs, starts):
        c0, c1 = st - lo, st - lo + im.shape[1]
        a, b = max(c0, 0), min(c1, width)
        if b > a:
            out[r:r + im.shape[0], a:b] = im[:, a - c0:b - c0]
        r += im.shape[0]
    return np.ascontiguousarray(np.rot90(out, 1))


# ----------------------------------------------------------------------------- OCR

@dataclass
class Word:
    text: str
    x0: int
    y0: int
    x1: int
    y1: int
    conf: float


@dataclass
class Line:
    text: str
    x0: int
    y0: int
    x1: int
    y1: int
    words: list[Word]
    strips: list[int] = field(default_factory=list)   # positions in the chain it crosses
    nodes: list[int] = field(default_factory=list)    # the node ids at those positions


def tesseract_words(gray: np.ndarray, lang: str, psm: int = 6) -> list[dict]:
    ok, png = cv2.imencode(".png", gray)
    env = dict(os.environ, OMP_THREAD_LIMIT="1", **({"TESSDATA_PREFIX": TESSDATA} if TESSDATA else {}))
    out = subprocess.run(["tesseract", "stdin", "stdout", "--psm", str(psm), "-l", lang,
                          "-c", "tessedit_create_tsv=1"],
                         input=png.tobytes(), capture_output=True, check=False, env=env)
    rows = list(csv.DictReader(io.StringIO(out.stdout.decode("utf-8", "replace")), delimiter="\t",
                               quoting=csv.QUOTE_NONE))
    return [r for r in rows if r.get("level") == "5" and (r.get("text") or "").strip()]


def _crop_rows(img: np.ndarray, pad: int = 12) -> tuple[np.ndarray, int]:
    ink = (img < 140).sum(1)
    rows = np.nonzero(ink > 0)[0]
    if len(rows) == 0:
        return img[:1], 0
    y0, y1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, img.shape[0])
    return img[y0:y1], y0


def read_lines(image: np.ndarray, lang: str = "srp+srp_latn", psm: int = 6,
               strip_edges: list[int] | None = None, nodes: list[int] | None = None) -> list[Line]:
    """OCR lines (left to right words) with boxes in `image` coordinates.

    strip_edges: x where each strip starts plus the final right edge (len n + 1);
    when given, each line lists the chain positions (and `nodes`) it passes through."""
    crop, y_off = _crop_rows(image)
    pad = 20
    g = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    groups: dict[tuple, list[Word]] = {}
    for w in tesseract_words(g, lang, psm):
        x0, y0 = int(w["left"]) - pad, int(w["top"]) - pad + y_off
        word = Word(w["text"].strip(), x0, y0, x0 + int(w["width"]), y0 + int(w["height"]),
                    float(w["conf"]))
        groups.setdefault((w["block_num"], w["par_num"], w["line_num"]), []).append(word)
    lines = []
    for ws in groups.values():
        ws.sort(key=lambda w: w.x0)
        ln = Line(normalize_script(" ".join(w.text for w in ws)), min(w.x0 for w in ws),
                  min(w.y0 for w in ws), max(w.x1 for w in ws), max(w.y1 for w in ws), ws)
        if strip_edges is not None:
            e = np.asarray(strip_edges)
            ln.strips = [k for k in range(len(e) - 1) if e[k] < ln.x1 and e[k + 1] > ln.x0]
            if nodes is not None:
                ln.nodes = [nodes[k] for k in ln.strips]
        lines.append(ln)
    lines.sort(key=lambda l: (l.y0, l.x0))
    return lines


def detect_lang(image: np.ndarray) -> str:
    """'srp' (Cyrillic) or 'srp_latn' from one OCR pass with both scripts."""
    lines = read_lines(image, "srp+srp_latn")
    text = " ".join(l.text for l in lines)
    cyr = sum("Ѐ" <= c <= "ӿ" for c in text)
    lat = sum(c.isascii() and c.isalpha() for c in text)
    return "srp" if cyr > lat else "srp_latn"


def letters(s: str) -> int:
    return sum(c.isalpha() for c in s)


# ----------------------------------------------------------------------------- scoring

@dataclass
class BandScore:
    lp: float            # total LM log-prob over usable lines
    chars: int           # their characters
    lines: list[str]     # OCR text, top to bottom (for review)
    per_line: list | None = None   # per sampled row: (log-prob, chars) or None (unusable)

    @property
    def f(self) -> float:
        return self.lp / self.chars if self.chars else 0.0


class TextScorer:
    """OCR + language-model score of chains and bands of strips, with caches.

    pieces: grayscale strips (rotated clockwise). lm: object with
    `_logprob(contexts, targets)` (lm.LineScorer) or `fluency(texts)` (e.g.
    lm.DiscriminatorScorer; then a line's log-prob is fluency * characters)."""

    def __init__(self, pieces: list[np.ndarray], lm, flips: bool = False, lang: str | None = None,
                 band_px: int = 240, align: int = 0, workers: int = 8, min_letters: int = 4,
                 max_lines: int | None = 16, per_call: int = 4, shift_fn=None):
        self.pieces, self.lm, self.flips = pieces, lm, flips
        self.max_lines = max_lines     # text lines sampled per band (None: all)
        self.shift_fn = shift_fn       # lengthwise alignment of neighbours (None: ink profiles)
        self.per_call = per_call       # bands stacked into one Tesseract call
        self.lang = lang
        self.band_px = band_px
        self.align = align
        self.workers = workers
        self.min_letters = min_letters
        self.widths = [p.shape[0] for p in pieces]
        self._band: dict[tuple, BandScore] = {}
        self.ocr_cache: dict[tuple, list[str]] = {}   # band nodes -> OCR lines; shareable
        self._crops: dict[tuple, list] = {}           # band nodes -> row spans of sampled lines
        self.clip = 12.0                              # max nats one line can contribute to a delta
        self._line: dict[str, float] = {}
        self._shift: dict = {}
        self.ocr_calls = 0
        self.ocr_seconds = 0.0
        self.lm_seconds = 0.0

    # -- helpers
    def width(self, node: int) -> int:
        return self.widths[node // 2] if self.flips else self.widths[node]

    def ensure_lang(self, chain: list[int]) -> str:
        """The Tesseract language: fixed if given, else both Serbian scripts (mixed piles)."""
        return self.lang or "srp+srp_latn"

    def line_logprobs(self, texts: list[str]) -> list[float]:
        todo = sorted({t for t in texts if t not in self._line})
        if todo:
            t0 = time.time()
            if hasattr(self.lm, "_logprob"):
                bos = getattr(self.lm, "bos", "\n")
                res = self.lm._logprob([bos] * len(todo), [" " + t for t in todo])
                for t, (lp, _) in zip(todo, res):
                    self._line[t] = float(lp)
            else:
                f = self.lm.fluency(todo)
                for t, v in zip(todo, f):
                    self._line[t] = float(v) * (len(t) + 1) if np.isfinite(v) else float("nan")
            self.lm_seconds += time.time() - t0
        return [self._line[t] for t in texts]

    def _clean(self, lines: list[Line]) -> list[str]:
        out = []
        for l in lines:
            t = " ".join(l.text.split())
            if letters(t) >= self.min_letters:
                out.append(t[:300])
        return out

    # -- bands
    def band_nodes(self, chain: list[int], lo: int, hi: int) -> tuple:
        """Nodes from about band_px left of position lo (a join lo-1|lo, or the
        chain start) to band_px right of position hi-1."""
        a, w = lo, 0
        while a > 0 and w < self.band_px:
            a -= 1
            w += self.width(chain[a])
        b, w = hi, 0
        while b < len(chain) and w < self.band_px:
            w += self.width(chain[b])
            b += 1
        return tuple(chain[a:b])

    def band_image(self, nodes: tuple) -> np.ndarray:
        """The band's strips composed in a fixed frame, reduced to at most max_lines
        text lines. The lines are found on the sum of the strips' own ink profiles
        (each right-aligned at the page top), which does not depend on their order,
        so the old and new bands of a move are read on exactly the same rows."""
        Lmax = max(view_image(self.pieces, v, self.flips).shape[1] for v in nodes)
        m = 2 * self.align + 8 if self.shift_fn is None else 400
        f0, f1 = -Lmax - m, m
        img = compose(self.pieces, list(nodes), self.flips, self.align, self._shift, frame=(f0, f1),
                      shift_fn=self.shift_fn)
        if self.max_lines is None:
            return img
        if self.shift_fn is None:
            prof = np.zeros(f1 - f0)
            for v in nodes:
                im = view_image(self.pieces, v, self.flips)
                ink = (im < 140).sum(0)                  # along the strip, page top last
                prof[-m - len(ink):-m] += ink
            on = prof[::-1] > 0                          # output rows: f1 - 1 - r
        else:
            # edge-model shifts can be large: rows come from the composed band itself
            # (no longer exactly order-invariant)
            on = (img < 140).sum(1) > 0
        segs, y = [], 0
        while y < len(on):
            if on[y]:
                s0 = y
                while y < len(on) and on[y]:
                    y += 1
                if y - s0 >= 8:
                    segs.append((s0, y))
            y += 1
        if not segs:
            return img[:1]
        segs = [(a, b) for a, b in segs if b - a <= 150] or segs     # drop logos and rules blocks
        if len(segs) > self.max_lines:
            mids = np.array([(a + b) / 2 for a, b in segs])
            anchors = (np.arange(self.max_lines) + 0.5) / self.max_lines * img.shape[0]
            pick = sorted({int(np.argmin(np.abs(mids - a))) for a in anchors})
            segs = [segs[k] for k in pick]
        pad = 6 + self.align // 2
        parts, spans, y = [], [], 0
        for a, b in segs:
            crop = img[max(a - pad, 0):b + pad]
            parts += [crop, np.full((24, img.shape[1]), 255, np.uint8)]
            spans.append((y, y + crop.shape[0]))
            y += crop.shape[0] + 24
        self._crops[tuple(nodes)] = spans
        return np.vstack(parts)

    def _ocr_bands(self, keys: list[tuple]) -> list[list[str]]:
        """OCR several bands in one Tesseract call (stacked, 60 px apart)."""
        imgs = [self.band_image(k) for k in keys]
        width = max(im.shape[1] for im in imgs)
        parts, spans, y = [], [], 0
        for im in imgs:
            parts += [np.pad(im, ((0, 0), (0, width - im.shape[1])), constant_values=255),
                      np.full((60, width), 255, np.uint8)]
            spans.append((y, y + im.shape[0]))
            y += im.shape[0] + 60
        t0 = time.time()
        lines = read_lines(np.vstack(parts), self.lang or "srp+srp_latn")
        self.ocr_seconds += time.time() - t0
        self.ocr_calls += 1
        if self.max_lines is None:
            out = [[] for _ in keys]
            for ln in lines:
                yc = (ln.y0 + ln.y1) / 2
                for k, (a, b) in enumerate(spans):
                    if a - 20 <= yc < b + 20:
                        out[k].append(ln)
                        break
            return [self._clean(o) for o in out]
        # one text per sampled row: words assigned by their centre, read left to right
        # (Tesseract may split a row whose strips are slightly offset into two lines)
        rows = []
        for k, (key, (a, b)) in enumerate(zip(keys, spans)):
            rows.append([(a + c0, a + c1) for c0, c1 in self._crops.get(key, [])])
        words = [[[] for _ in r] for r in rows]
        for ln in lines:
            for w in ln.words:
                yc = (w.y0 + w.y1) / 2
                for k, r in enumerate(rows):
                    if spans[k][0] - 12 <= yc < spans[k][1] + 12:
                        j = min(range(len(r)), key=lambda j: 0 if r[j][0] <= yc < r[j][1] else
                                min(abs(yc - r[j][0]), abs(yc - r[j][1])), default=None)
                        if j is not None:
                            words[k][j].append(w)
                        break
        return [[normalize_script(" ".join(w.text for w in sorted(ws, key=lambda w: w.x0))) for ws in wk]
                for wk in words]

    def bands(self, keys: list[tuple]) -> list[BandScore]:
        """Scores of many bands; OCR of the uncached ones runs in parallel."""
        todo = [k for k in dict.fromkeys(keys) if k not in self._band]
        if todo:
            ocr = [k for k in todo if k not in self.ocr_cache]
            if ocr:
                per = max(1, min(self.per_call, math.ceil(len(ocr) / self.workers)))
                groups = [ocr[i:i + per] for i in range(0, len(ocr), per)]
                with ThreadPoolExecutor(self.workers) as ex:
                    for g, res in zip(groups, ex.map(self._ocr_bands, groups)):
                        for k, ts in zip(g, res):
                            self.ocr_cache[k] = ts
            texts = [self.ocr_cache[k] for k in todo]
            keep = [[" ".join(t.split())[:300] for t in ts] for ts in texts]
            usable = [t for ts in keep for t in ts if letters(t) >= self.min_letters]
            lp_of = dict(zip(usable, self.line_logprobs(usable)))
            for k, ts in zip(todo, keep):
                per = [(lp_of[t], len(t) + 1) if t in lp_of and np.isfinite(lp_of[t]) else None for t in ts]
                good = [x for x in per if x is not None]
                self._band[k] = BandScore(sum(v for v, _ in good), sum(n for _, n in good),
                                          [t for t in ts if t], per)
        return [self._band[k] for k in keys]

    @staticmethod
    def combine(scores: list[BandScore]) -> tuple[float, int]:
        lp = sum(s.lp for s in scores)
        n = sum(s.chars for s in scores)
        return (lp / n if n else 0.0), n

    def delta(self, old: list[tuple], new: list[tuple]) -> float:
        """Text change (nats, per-character scaled) from old bands to new bands."""
        sc = self.bands(old + new)
        so, sn = sc[:len(old)], sc[len(old):]
        if (len(so) == len(sn) == 1 and so[0].per_line is not None and sn[0].per_line is not None
                and len(so[0].per_line) == len(sn[0].per_line) and sorted(old[0]) == sorted(new[0])):
            # paired bands (same strips, same rows): sum of per-row changes, each clipped
            d = 0.0
            for a, b in zip(so[0].per_line, sn[0].per_line):
                if a is None or b is None:
                    continue
                d += float(np.clip((b[0] / b[1] - a[0] / a[1]) * (a[1] + b[1]) / 2, -self.clip, self.clip))
            return d
        fo, no = self.combine(so)
        fn, nn = self.combine(sn)
        if no == 0 or nn == 0:
            return 0.0
        return (fn - fo) * (no + nn) / 2

    # -- whole chains
    def chain_lines(self, chain: list[int]) -> list[Line]:
        img = compose(self.pieces, chain, self.flips, self.align, self._shift, shift_fn=self.shift_fn)
        edges = np.cumsum([0] + [self.width(v) for v in chain])
        t0 = time.time()
        lines = read_lines(img, self.ensure_lang(chain), strip_edges=list(edges), nodes=list(chain))
        self.ocr_seconds += time.time() - t0
        self.ocr_calls += 1
        return lines

    def text_score(self, chains: list[list[int]] | list[int]) -> float:
        """Sum over lines of LM log-prob, per character (whole-page OCR of each chain)."""
        if chains and isinstance(chains[0], (int, np.integer)):
            chains = [chains]
        texts = []
        for c in chains:
            texts += self._clean(self.chain_lines(list(c)))
        lps = self.line_logprobs(texts)
        good = [(t, v) for t, v in zip(texts, lps) if np.isfinite(v)]
        n = sum(len(t) + 1 for t, _ in good)
        return sum(v for _, v in good) / n if n else 0.0


# ----------------------------------------------------------------------------- moves

Chains = list[list[int]]


def joins_of(chains: Chains) -> set[tuple[int, int]]:
    return {(a, b) for c in chains for a, b in zip(c, c[1:])}


def _locate(chains: Chains) -> dict[int, tuple[int, int]]:
    return {v: (ci, k) for ci, c in enumerate(chains) for k, v in enumerate(c)}


def affected_bands(ts: TextScorer, chains: Chains, joins: set, ends: set) -> list[tuple]:
    """Bands covering the given joins (a, b) and chain ends ('start'|'end', node)
    of `chains`; joins closer than a band are merged into one band."""
    loc = _locate(chains)
    spans: dict[int, list[tuple[int, int]]] = {}
    for a, b in joins:
        ci, k = loc[a]
        spans.setdefault(ci, []).append((k + 1, k + 1))       # join sits before position k+1
    for kind, v in ends:
        ci, k = loc[v]
        spans.setdefault(ci, []).append((k, k) if kind == "start" else (k + 1, k + 1))
    out = []
    for ci, sp in spans.items():
        sp.sort()
        groups = [list(sp[0])]
        for lo, hi in sp[1:]:
            # merge when bands would overlap (positions within ~2 bands of strips)
            gap = sum(ts.width(v) for v in chains[ci][groups[-1][1]:lo])
            if gap < 2 * ts.band_px:
                groups[-1][1] = max(groups[-1][1], hi)
            else:
                groups.append([lo, hi])
        out += [ts.band_nodes(chains[ci], lo, hi) for lo, hi in groups]
    return out


def chain_ends(chains: Chains) -> set:
    return {("start", c[0]) for c in chains if c} | {("end", c[-1]) for c in chains if c}


def move_bands(ts: TextScorer, old: Chains, new: Chains, max_span: int = 24) -> tuple[list[tuple], list[tuple]]:
    """Bands of `old` and of `new` around the joins and chain ends that differ.

    When the move permutes strips inside one chain within `max_span` positions,
    the two bands cover the same positions and hence the same strips (paired:
    only their order differs), so their text differs only at the changed seams."""
    if len(old) == len(new) == 1 and len(old[0]) == len(new[0]):
        o, n = old[0], new[0]
        diff = [k for k in range(len(o)) if o[k] != n[k]]
        if diff and diff[-1] - diff[0] < max_span:
            lo, hi = diff[0], diff[-1] + 1
            a, w = lo, 0
            while a > 0 and w < ts.band_px:
                a -= 1
                w += ts.width(o[a])
            b, w = hi, 0
            while b < len(o) and w < ts.band_px:
                w += ts.width(o[b])
                b += 1
            return [tuple(o[a:b])], [tuple(n[a:b])]
    jo, jn = joins_of(old), joins_of(new)
    eo, en = chain_ends(old), chain_ends(new)
    return (affected_bands(ts, old, jo - jn, eo - en), affected_bands(ts, new, jn - jo, en - eo))


def is_paired(old: Chains, new: Chains, max_span: int = 24) -> bool:
    if not (len(old) == len(new) == 1 and len(old[0]) == len(new[0])):
        return False
    diff = [k for k in range(len(old[0])) if old[0][k] != new[0][k]]
    return bool(diff) and diff[-1] - diff[0] < max_span


def text_delta(ts: TextScorer, old: Chains, new: Chains) -> float:
    """Text change of going from `old` to `new` (> 0: new reads better)."""
    ob, nb = move_bands(ts, old, new)
    if not ob and not nb:
        return 0.0
    return ts.delta(ob, nb)


def prefetch(ts: TextScorer, pairs: list[tuple[Chains, Chains]]) -> None:
    """OCR and score, in one parallel batch, every band that text_delta will need."""
    keys = []
    for old, new in pairs:
        ob, nb = move_bands(ts, old, new)
        keys += ob + nb
    ts.bands(keys)


def edge_value(chains: Chains, L: np.ndarray, break_logodds: float) -> float:
    """Sum of join log-odds, plus break_logodds for every chain beyond the first."""
    return float(sum(L[a, b] for a, b in joins_of(chains))) + break_logodds * (len(chains) - 1)


def _flip(v: int) -> int:
    return v ^ 1


def propose(chains: Chains, L: np.ndarray, join: tuple[int, int], flips: bool, k: int = 4,
            max_seg: int = 4, break_logodds: float = 0.0, allow_split: bool = True) -> list[tuple[str, Chains]]:
    """Candidate orders that change the join a|b (allow_split=False: the number of
    chains never grows, e.g. for one known page)."""
    a, b = join
    loc = _locate(chains)
    ci, p = loc[b]                       # b at position p, a at p - 1
    c = chains[ci]
    out: list[tuple[str, Chains]] = []

    def replace(ci_new: dict[int, list[int]], drop_empty=True) -> Chains:
        res = [ci_new.get(i, ch) for i, ch in enumerate(chains)]
        return [x for x in res if x] if drop_empty else res

    # adjacent swaps around the join
    for i in (p - 2, p - 1, p):
        if 0 <= i and i + 1 < len(c):
            cc = c.copy()
            cc[i], cc[i + 1] = cc[i + 1], cc[i]
            out.append(("swap", replace({ci: cc})))
    # split at the join
    if allow_split:
        out.append(("split", replace({ci: c[:p]}) + [c[p:]]))
    # relocate a segment starting at b (or ending at a) to the best edge positions
    nodes = [v for ch in chains for v in ch]
    for s0, s1 in [(p, p + m) for m in range(1, max_seg + 1)] + [(p - m, p) for m in range(1, max_seg + 1)]:
        if s0 < 0 or s1 > len(c) or s1 - s0 >= len(c):
            continue
        seg = c[s0:s1]
        rest = [x for i, ch in enumerate(chains) for x in ([c[:s0] + c[s1:]] if i == ci else [ch])]
        # insertion points: after node x (x, seg[0]) / before chain start
        scores = []
        for ri, ch in enumerate(rest):
            for q in range(len(ch) + 1):
                left = ch[q - 1] if q > 0 else None
                right = ch[q] if q < len(ch) else None
                if ri == ci and q == s0:
                    continue                                  # where it came from
                g = (L[left, seg[0]] if left is not None else break_logodds) + \
                    (L[seg[-1], right] if right is not None else break_logodds) - \
                    (L[left, right] if left is not None and right is not None else break_logodds)
                scores.append((g, ri, q))
        scores.sort(reverse=True)
        for g, ri, q in scores[:k]:
            new = [ch.copy() for ch in rest]
            new[ri] = new[ri][:q] + seg + new[ri][q:]
            out.append((f"move{len(seg)}", [x for x in new if x]))
        if allow_split:   # as its own chain
            out.append((f"move{len(seg)}", [x for x in rest if x] + [seg]))
        if flips:   # turn the segment over in place: reversed order, each view flipped
            cc = c[:s0] + [_flip(v) for v in reversed(seg)] + c[s1:]
            out.append((f"flip{len(seg)}", replace({ci: cc})))
    # bring a's best alternative successor next to a (with its run of up to max_seg)
    alt = [int(x) for x in np.argsort(-L[a])[:k + 2] if int(x) != b and int(x) in loc and int(x) != a]
    for x in alt[:k]:
        xi, xp = loc[x]
        xc = chains[xi]
        for m in (1, 2):
            if xp + m > len(xc):
                continue
            seg = xc[xp:xp + m]
            if a in seg:
                continue
            new = [ch.copy() for ch in chains]
            new[xi] = xc[:xp] + xc[xp + m:]
            ai, ap = _locate(new)[a]
            new[ai] = new[ai][:ap + 1] + seg + new[ai][ap + 1:]
            out.append((f"alt{m}", [y for y in new if y]))
    # merge: chain ending at a's chain end with the best chain start
    starts = {ch[0]: i for i, ch in enumerate(chains)}
    if p == len(c) - 1 or True:
        last = c[-1]
        best = sorted(((L[last, s], s) for s in starts if starts[s] != ci), reverse=True)[:2]
        for _, s in best:
            new = [ch for i, ch in enumerate(chains) if i not in (ci, starts[s])] + [c + chains[starts[s]]]
            out.append(("merge", new))
    return out


def join_confidence(chains: Chains, L: np.ndarray) -> list[tuple[float, tuple[int, int]]]:
    """Edge margin of each join: L[a, b] minus the best alternative for a or for b."""
    out = []
    for a, b in joins_of(chains):
        ra = np.delete(L[a], [a, b])
        cb = np.delete(L[:, b], [a, b])
        alt = max(ra.max() if len(ra) else -np.inf, cb.max() if len(cb) else -np.inf)
        out.append((float(L[a, b] - alt), (a, b)))
    out.sort()
    return out


@dataclass
class SearchLog:
    accepted: list = field(default_factory=list)
    evaluated: int = 0
    seconds: float = 0.0


def local_search(ts: TextScorer, chains: Chains, L: np.ndarray, budget: int = 200, lam: float = 1.0,
                 break_logodds: float = 0.0, n_weak: int | None = None, prefilter: int = 8,
                 max_margin: float | None = None, text_focus: bool = True, allow_split: bool = True,
                 paired_only: bool = False,
                 min_edge_delta: float = -8.0, max_rounds: int = 3,
                 is_true: callable | None = None) -> tuple[Chains, SearchLog]:
    """Improve `chains` by  sum edge log-odds + lam * text  with local moves.

    Each round ranks joins by edge margin (lowest first, the joins the edge model
    is least sure of; with text_focus, by the mean of that rank and the rank of
    the text fluency of the band around the join), proposes moves that change each weak join, keeps the
    `prefilter` best by edge change (above min_edge_delta), scores their text
    change from OCR'd bands, and applies the best improving move. `budget`
    caps the number of text evaluations (moves scored with text)."""
    t0 = time.time()
    log = SearchLog()
    chains = [list(c) for c in chains if c]
    flips = ts.flips
    for _ in range(max_rounds):
        improved = False
        weak = join_confidence(chains, L)
        if text_focus and weak:
            # order by the mean of two ranks: edge margin and the text fluency of
            # the band around the join (one parallel OCR batch, cached afterwards)
            loc = _locate(chains)
            keys = [ts.band_nodes(chains[loc[b][0]], loc[b][1], loc[b][1]) for _, (a, b) in weak]
            f = np.array([x.f if x.chars else 0.0 for x in ts.bands(keys)])
            m = np.array([w[0] for w in weak])
            rank = np.argsort(np.argsort(m)) + np.argsort(np.argsort(f))
            weak = [weak[i] for i in np.argsort(rank, kind="stable")]
        if max_margin is not None:
            weak = [w for w in weak if w[0] < max_margin]
        if n_weak is not None:
            weak = weak[:n_weak]
        # chain ends are weak spots too: try merges from every chain end
        todo = [j for _, j in weak]

        def candidates(join):
            base = edge_value(chains, L, break_logodds)
            cand, seen = [], set()
            for kind, new in propose(chains, L, join, flips, break_logodds=break_logodds, allow_split=allow_split):
                key = tuple(tuple(c) for c in sorted(new))
                if key in seen:
                    continue
                seen.add(key)
                if paired_only and not is_paired(chains, new):
                    continue
                de = edge_value(new, L, break_logodds) - base
                if de >= min_edge_delta:
                    cand.append((de, kind, new))
            cand.sort(key=lambda x: -x[0])
            return cand[:prefilter]

        # one parallel OCR batch for the candidates of every weak join of this round
        # (bands far from an accepted move stay valid, so later joins mostly hit the cache)
        n_left = max(budget - log.evaluated, 0)
        pre, count = [], 0
        for join in todo:
            if count >= n_left:
                break
            c = candidates(join)
            pre += [(chains, new) for _, _, new in c]
            count += len(c)
        if lam:
            prefetch(ts, pre)
        for join in todo:
            if log.evaluated >= budget:
                break
            if join not in joins_of(chains):
                continue
            cand = candidates(join)
            if not cand:
                continue
            if lam:
                prefetch(ts, [(chains, new) for _, _, new in cand])
            best = None
            for de, kind, new in cand:
                dt = text_delta(ts, chains, new) if lam else 0.0   # lam = 0: edge-only control, no OCR
                log.evaluated += 1
                obj = de + lam * dt
                if obj > 1e-6 and (best is None or obj > best[0]):
                    best = (obj, de, dt, kind, new)
            if best is not None:
                obj, de, dt, kind, new = best
                ob, nb = move_bands(ts, chains, new) if lam else ([], [])
                log.accepted.append({"kind": kind, "edge": de, "text": dt, "obj": obj, "join": join,
                                     "before": [list(c) for c in chains], "after": [list(c) for c in new],
                                     "text_before": [l for b in ts.bands(ob) for l in b.lines],
                                     "text_after": [l for b in ts.bands(nb) for l in b.lines]})
                chains = new
                improved = True
        if not improved or log.evaluated >= budget:
            break
    log.seconds = time.time() - t0
    return chains, log


def join_text_evidence(ts: TextScorer, chains: Chains, join: tuple[int, int], L: np.ndarray | None = None,
                       k: int = 4) -> dict:
    """Text confidence of one join a|b: how much better the text reads with it
    than with the best alternative (b's slot taken by another strip, from a's top-k
    edge candidates, or the chain split here). Returns the seam text too."""
    a, b = join
    loc = _locate(chains)
    ci, p = loc[b]
    c = chains[ci]
    here = ts.bands([ts.band_nodes(c, p, p)])[0]
    alts = []
    cands = [int(x) for x in (np.argsort(-L[a]) if L is not None else range(len(ts.pieces)))
             if int(x) not in (a, b) and int(x) in loc][:k]
    for x in cands:
        xi, xp = loc[x]
        new = [ch.copy() for ch in chains]
        new[xi] = new[xi][:xp] + new[xi][xp + 1:]
        ai, ap = _locate([y for y in new if y])[a] if True else None
        new = [y for y in new if y]
        new[ai] = new[ai][:ap + 1] + [x] + new[ai][ap + 1:]
        alts.append((text_delta(ts, chains, new), f"insert {x}", new))
    split = [ch for i, ch in enumerate(chains) if i != ci] + [c[:p], c[p:]]
    alts.append((text_delta(ts, chains, split), "split", split))
    best = max(alts, key=lambda x: x[0])
    return {"join": join, "text_margin": -best[0], "best_alternative": best[1],
            "alternatives": [(d, kind) for d, kind, _ in alts], "seam_lines": here.lines,
            "seam_fluency": here.f}

"""Turn piece scans into upright, deskewed strips with per-column edge profiles.

Steps per scan:
  1. Background colour from the image border; paper = pixels far from it.
  2. Largest component, holes filled, gives the paper silhouette.
  3. minAreaRect gives the skew; rotate so the strip lies horizontal and crop.
  4. Score upright vs 180°: in Latin script, ascenders and capitals put more
     ink above the x-height band than descenders put below it. The score is
     weak on a single strip, so the solver keeps both orientations and decides
     per assembled page (see `rotated`).
  5. Robust top/bottom edge per column, so letters cut at the edge count as ink,
     not as notches in the paper.
  6. Text-line layout: line centres, x-height, left margin.

Scan resolution: every pixel constant downstream (edge bands, contour windows,
page widths, the feed detector, EdgeNet's shift range) assumes MODEL_DPI, the
resolution the models were trained at. load_dataset reads each scan's resolution
and resamples it to MODEL_DPI before extraction; a scan whose resolution is not
known is refused (see scan_dpi).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, percentile_filter

EDGE_BAND = 4          # rows of ink taken inward from each cut edge
EDGE_SKIP = 2          # rows right at the edge are a blur of paper and backing

MODEL_DPI = 300        # resolution of the simulated scans every model was trained on
ASSUME_DPI_ENV = "STRIP_ASSUME_DPI"   # explicit opt-in for scans that carry no resolution
MIN_FILE_DPI = 150     # file densities below this are software defaults (72, 96), not scans
# Generation-1 sets (strip.generate, cross-cut "stack" and "individual" pieces) are read
# at their own resolution, as the generation-1 pipeline was built on them
NATIVE_MODES = ("stack", "individual")


@dataclass
class TextLine:
    top: int
    bottom: int
    core_top: int        # x-height band
    core_bottom: int

    @property
    def center(self) -> float:
        return (self.core_top + self.core_bottom) / 2


@dataclass
class Piece:
    id: str
    rgb: np.ndarray              # upright, deskewed, cropped; float32 0-255
    ink: np.ndarray              # darkness 0..1 inside the paper, 0 outside
    top: np.ndarray              # per-column top edge row (float)
    bottom: np.ndarray           # per-column bottom edge row (float)
    flipped: bool                # this view is the scan turned 180°
    orient_score: float          # >0 looks upright, <0 looks upside down, ~0 unknown
    tint: np.ndarray             # median paper colour
    lines: list[TextLine] = field(default_factory=list)
    top_roughness: float = 0.0   # residual of the edge around a straight fit
    bottom_roughness: float = 0.0
    left_margin: float = float("nan")

    @property
    def width(self) -> int:
        return self.rgb.shape[1]

    @property
    def height(self) -> float:
        return float(np.median(self.bottom - self.top))

    def edge_band(self, side: str, rows: int = EDGE_BAND, skip: int = EDGE_SKIP) -> np.ndarray:
        """Ink in `rows` rows next to the top or bottom edge, nearest row first,
        starting `skip` rows in from the edge."""
        h = self.ink.shape[0]
        x = np.arange(self.width)
        out = np.zeros((rows, self.width), np.float32)
        for r in range(rows):
            if side == "top":
                y = np.clip(np.ceil(self.top).astype(int) + skip + r, 0, h - 1)
            else:
                y = np.clip(np.floor(self.bottom).astype(int) - 1 - skip - r, 0, h - 1)
            out[r] = self.ink[y, x]
        return out


def _background(img: np.ndarray) -> np.ndarray:
    border = np.concatenate([img[:2].reshape(-1, 3), img[-2:].reshape(-1, 3),
                             img[:, :2].reshape(-1, 3), img[:, -2:].reshape(-1, 3)])
    return np.median(border, axis=0)


def _paper_mask(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
    dist = np.linalg.norm(img - bg[None, None, :], axis=2)
    cand = (dist > 45).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if n < 2:
        return cand.astype(bool)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return binary_fill_holes(labels == biggest)


def _rotate(img: np.ndarray, angle: float, center, size, border) -> np.ndarray:
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    w, h = size
    m[0, 2] += w / 2 - center[0]
    m[1, 2] += h / 2 - center[1]
    interp = cv2.INTER_NEAREST if img.dtype == np.uint8 and img.ndim == 2 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, m, (int(w), int(h)), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-column paper extent: raw (for roughness) and lightly smoothed.

    With a coloured backing, ink cut at the edge is part of the silhouette, so
    only scanner noise and JPEG ringing need smoothing.
    """
    h, w = mask.shape
    has = mask.any(axis=0)
    top = np.where(has, mask.argmax(axis=0), h).astype(np.float32)
    bot = np.where(has, h - mask[::-1].argmax(axis=0), 0).astype(np.float32)
    return (top, bot, percentile_filter(top, 50, size=5, mode="nearest"),
            percentile_filter(bot, 50, size=5, mode="nearest"))


def _roughness(edge: np.ndarray) -> float:
    x = np.arange(edge.size)
    fit = np.polyval(np.polyfit(x, edge, 1), x)
    return float(np.mean(np.abs(edge - fit)))


def _text_lines(ink: np.ndarray, top: np.ndarray, bottom: np.ndarray) -> list[TextLine]:
    h, w = ink.shape
    prof = ink.sum(axis=1)
    on = prof > max(0.004 * w, 2.0)
    lines = []
    y = 0
    while y < h:
        if not on[y]:
            y += 1
            continue
        s = y
        while y < h and on[y]:
            y += 1
        e = y
        if e - s >= 4:
            seg = prof[s:e]
            core = np.where(seg > 0.5 * seg.max())[0]
            lines.append(TextLine(s, e, s + int(core[0]), s + int(core[-1]) + 1))
    return lines


def _orientation(ink: np.ndarray, lines: list[TextLine], top: float, bottom: float) -> float:
    """Ink above minus below the x-height band, over lines not touching a cut edge."""
    prof = ink.sum(axis=1)
    score, total = 0.0, 0.0
    for ln in lines:
        if ln.top <= top + 2 or ln.bottom >= bottom - 2:
            continue
        above = prof[ln.top:ln.core_top].sum()
        below = prof[ln.core_bottom:ln.bottom].sum()
        score += above - below
        total += prof[ln.top:ln.bottom].sum()
    return score / total if total else 0.0


def extract(img_rgb: np.ndarray, piece_id: str = "") -> Piece:
    img = img_rgb.astype(np.float32)
    bg = _background(img)
    mask = _paper_mask(img, bg)

    pts = cv2.findNonZero(mask.astype(np.uint8))
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
    if rw < rh:
        rw, rh, angle = rh, rw, angle + 90
    # Smallest rotation that levels the long axis, so deskewing never adds a 180° turn
    angle = (angle + 90) % 180 - 90
    size = (rw + 6, rh + 6)
    rgb = _rotate(img, angle, (cx, cy), size, bg.tolist())
    m = _rotate(mask.astype(np.uint8), angle, (cx, cy), size, 0).astype(bool)

    # Crop columns to the page's left and right edges (factory edges, straight)
    cols = np.where(m.sum(axis=0) > 0.5 * np.median(m.sum(axis=0)[m.any(axis=0)]))[0]
    rows = np.where(m.any(axis=1))[0]
    rgb = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    m = m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    raw_top, raw_bot, top, bot = _edges(m)
    h = m.shape[0]
    inside = (np.arange(h)[:, None] >= top[None]) & (np.arange(h)[:, None] < bot[None])

    gray = rgb.mean(axis=2)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    paper_px = rgb[inside & m]
    tint = np.median(paper_px, axis=0) if len(paper_px) else np.full(3, 255.0)
    paper_level = float(np.percentile(gray[inside & m], 75)) if inside.any() else 255.0
    ink = np.clip((paper_level - 25 - gray) / max(paper_level - 60, 1), 0, 1)
    # Ink is dark and colourless; the blue backing showing through a tear is neither
    ink *= np.clip((60 - chroma) / 30, 0, 1)
    ink = np.where(inside & m, ink, 0.0).astype(np.float32)

    lines = _text_lines(ink, top, bot)
    score = _orientation(ink, lines, float(np.median(top)), float(np.median(bot)))
    return Piece(piece_id, rgb, ink, top, bot, False, score, tint, lines,
                 _roughness(raw_top), _roughness(raw_bot), _left_margin(ink, lines))


def _left_margin(ink: np.ndarray, lines: list[TextLine]) -> float:
    """Median first ink column over text lines; nan if there are none."""
    starts = []
    for ln in lines:
        if ln.bottom - ln.top < 6:
            continue
        cols = np.where(ink[ln.top:ln.bottom].max(axis=0) > 0.5)[0]
        if cols.size:
            starts.append(cols[0])
    return float(np.median(starts)) if starts else float("nan")


def rotated(p: Piece) -> Piece:
    """The same piece turned 180°."""
    h = p.ink.shape[0]
    ink = p.ink[::-1, ::-1].copy()
    top, bot = (h - p.bottom[::-1]).copy(), (h - p.top[::-1]).copy()
    lines = _text_lines(ink, top, bot)
    return Piece(p.id, p.rgb[::-1, ::-1].copy(), ink, top, bot, not p.flipped, -p.orient_score,
                 p.tint, lines, p.bottom_roughness, p.top_roughness, _left_margin(ink, lines))


class ScanResolutionError(ValueError):
    """A scan's resolution is unknown or contradictory, so it cannot be brought to MODEL_DPI."""


def _pair(v) -> tuple[float, float]:
    x, y = (v, v) if np.isscalar(v) else v
    return float(x), float(y)


def file_dpi(path: Path) -> tuple[float, float] | None:
    """(x, y) resolution stored in the image file (JFIF, PNG pHYs, TIFF), or None.

    Densities under MIN_FILE_DPI are taken as none: 72 and 96 are what editing
    software writes, not what a scanner measured."""
    from PIL import Image
    with Image.open(path) as im:
        d = im.info.get("dpi")
    if not d:
        return None
    d = tuple(round(v, 1) for v in _pair(d))      # PNG stores px per metre: 600 dpi reads 599.9988
    return d if min(d) >= MIN_FILE_DPI else None


def scan_dpi(manifest: dict, entry: dict, path: Path,
             assume: float | None = None) -> tuple[float, float]:
    """(x, y) resolution of one scan: the manifest's (the piece's own "dpi", else
    scenario.dpi), else the image file's. A manifest value the file contradicts by
    more than 2 % is refused. With none of these, `assume` (or the STRIP_ASSUME_DPI
    environment variable) is used if given, and the scan is refused otherwise."""
    stated = entry.get("dpi", manifest.get("scenario", {}).get("dpi"))
    stored = file_dpi(path)
    if stated is not None:
        stated = _pair(stated)
        if stored is not None and max(abs(a / b - 1) for a, b in zip(stated, stored)) > 0.02:
            raise ScanResolutionError(
                f"{path}: the manifest says {stated[0]:g}x{stated[1]:g} dpi, the image file "
                f"says {stored[0]:g}x{stored[1]:g} dpi; correct the manifest's \"dpi\"")
        return stated
    if stored is not None:
        return stored
    if assume is None and os.environ.get(ASSUME_DPI_ENV):
        assume = float(os.environ[ASSUME_DPI_ENV])
    if assume is None:
        raise ScanResolutionError(
            f"{path}: scan resolution unknown (no \"dpi\" in the manifest's scenario or piece "
            f"entry, none in the image file). The models assume {MODEL_DPI} dpi; state the "
            f"scanner's dpi in manifest.json, or set {ASSUME_DPI_ENV}=<dpi> to assume one")
    return _pair(assume)


def read_scan(path: Path, dpi: tuple[float, float] | None) -> np.ndarray:
    """RGB scan, resampled from `dpi` to MODEL_DPI (None: as stored)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    if dpi is not None and dpi != (MODEL_DPI, MODEL_DPI):
        fx, fy = MODEL_DPI / dpi[0], MODEL_DPI / dpi[1]
        interp = cv2.INTER_AREA if fx * fy < 1 else cv2.INTER_LINEAR
        img = cv2.resize(img, None, fx=fx, fy=fy, interpolation=interp)
    return np.ascontiguousarray(img[..., ::-1])


def _load_one(args) -> Piece:
    """(id, path) reads the scan as stored; (id, path, dpi) resamples it to MODEL_DPI."""
    pid, path, *dpi = args
    return extract(read_scan(path, dpi[0] if dpi else None), pid)


def scan_jobs(dataset: Path, manifest: dict, assume_dpi: float | None = None) -> list[tuple]:
    """(id, path, dpi) per manifest piece, for _load_one; dpi is None for NATIVE_MODES."""
    native = manifest.get("scenario", {}).get("mode") in NATIVE_MODES
    jobs = []
    for e in manifest["pieces"]:
        path = Path(dataset) / e["file"]
        jobs.append((e["id"], path, None if native else scan_dpi(manifest, e, path, assume_dpi)))
    return jobs


def load_dataset(dataset: Path, manifest: dict, workers: int = 8,
                 assume_dpi: float | None = None) -> list[Piece]:
    """Every manifest piece extracted at MODEL_DPI. Raises ScanResolutionError when a
    scan's resolution is unknown, unless `assume_dpi` (or STRIP_ASSUME_DPI) is given."""
    jobs = scan_jobs(dataset, manifest, assume_dpi)
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_load_one, jobs, chunksize=8))

"""Virtual strip shredding of a page image, in memory.

The cutting, fraying, ink loss, bowing and scanning come from strip.shredder
(calibrated against real S-CDIP strips); here every knob is drawn per page from
a wide range around its calibrated default, so the model sees milder and much
harsher shredders than the one it will meet. Before cutting, the page itself is
varied the way printing and copying vary it: toner density, bold or thin
strokes, binarised photocopies, blur, speckle, small scale changes.

Output pieces are exactly what a dataset's pieces/<id>.jpg would hold (RGB,
rotated 90° clockwise onto the blue backing), so training goes through the same
pieces.extract as inference.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .. import shredder as S
from ..generate import paper

MM_PER_INCH = 25.4


def vary_page(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Print / copy variation of a clean 300 dpi page (uint8 RGB in and out)."""
    g = img.astype(np.float32)
    if rng.random() < 0.3:                                  # scale (dpi, copier zoom)
        s = rng.uniform(0.95, 1.05)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.25:                                 # bolder or thinner strokes
        k = np.ones((2, 2), np.uint8)
        g = cv2.erode(g, k) if rng.random() < 0.5 else cv2.dilate(g, k)
    if rng.random() < 0.35:                                 # pale toner / ink-jet gray
        g = 255 - (255 - g) * rng.uniform(0.45, 0.9)
    if rng.random() < 0.2:                                  # black-and-white photocopy
        b = cv2.GaussianBlur(g.mean(axis=2), (0, 0), rng.uniform(0.5, 1.5))
        g = np.where(b < rng.uniform(110, 200), rng.uniform(0, 50), 255).astype(np.float32)
        g = np.repeat(g[..., None], 3, axis=2)
    if rng.random() < 0.25:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.4, 1.2))
    if rng.random() < 0.2:                                  # copier speckle
        sp = rng.random(g.shape) < rng.uniform(1e-4, 2e-3)
        g[sp] = rng.uniform(0, 120)
    if rng.random() < 0.1:                                  # gray-scale print of a colour page
        g = np.repeat(g.mean(axis=2, keepdims=True), 3, axis=2)
    return np.clip(g, 0, 255).astype(np.uint8)


def random_params(rng: np.random.Generator, strip_mm: tuple[float, float] = (3.5, 8.0)) -> S.Params:
    """Shredder knobs drawn around their calibrated defaults."""
    p = S.Params()

    def f(x, lo=0.4, hi=2.2):
        return float(x * np.exp(rng.uniform(np.log(lo), np.log(hi))))

    return replace(
        p, strip_mm=float(rng.uniform(*strip_mm)),
        width_jitter=f(p.width_jitter, 0.3, 2.0), feed_skew_deg=f(p.feed_skew_deg),
        wander_px=f(p.wander_px), fray_shared_px=f(p.fray_shared_px),
        fray_loss_px=f(p.fray_loss_px, 0.3, 2.5), fray_mid_px=f(p.fray_mid_px),
        fray_hf_px=f(p.fray_hf_px), notch_rate=f(p.notch_rate, 0.2, 3.0),
        notch_depth_px=f(p.notch_depth_px), whisker_px=f(p.whisker_px),
        ink_band_px=f(p.ink_band_px, 0.4, 2.5), ink_loss=min(0.95, f(p.ink_loss, 0.2, 2.5)),
        smear_px=f(p.smear_px, 0.2, 2.0), crush_dark=f(p.crush_dark, 0.2, 2.5),
        bow_px=f(p.bow_px, 0.3, 2.5), wave_px=f(p.wave_px), curl_shade=f(p.curl_shade, 0.2, 2.5),
        stretch_sd=f(p.stretch_sd, 0.3, 2.0), skew_deg=f(p.skew_deg, 0.3, 2.5),
        edge_shadow=f(p.edge_shadow, 0.2, 2.0), blur_min=f(p.blur_min, 0.5, 1.6),
        blur_max=f(p.blur_max, 0.6, 1.8), noise_sigma=f(p.noise_sigma, 0.3, 2.5),
        scan_jpeg_min=int(rng.integers(55, 92)), scan_jpeg_max=97,
        seed=int(rng.integers(1 << 30)))


def shred_page(page: np.ndarray, rng: np.random.Generator, p: S.Params | None = None,
               vary: bool = True) -> list[tuple[int, np.ndarray, float]]:
    """Cut a page (RGB or gray uint8) into vertical strips and scan each one.

    Returns (strip index left to right, piece RGB uint8 as in a dataset, ink
    fraction of the strip) for every strip that is not a sliver."""
    p = p or random_params(rng)
    if p.blur_max < p.blur_min:
        p = replace(p, blur_max=p.blur_min)
    rgb = page if page.ndim == 3 else np.repeat(page[..., None], 3, axis=2)
    if vary:
        rgb = vary_page(rgb, rng)
    gray = rgb.mean(axis=2)
    tint = np.clip(np.array([0.995, 0.985, 0.96]) + rng.normal(0, 0.012, 3), 0.9, 1.0)
    gray_ink = gray < S.INK_LEVEL
    img = paper(rgb, tint, rng).astype(np.float32)
    h, w = img.shape[:2]
    cuts = S.page_cuts(w, h, gray_ink, p, rng)
    lines = [None] + [c.line for c in cuts] + [None]
    out = []
    for k in range(len(cuts) + 1):
        srgb, a, x0, _ = S.strip_rgba(img, lines[k], lines[k + 1], p, rng)
        if (a > 0.5).sum(axis=1).mean() < 0.8 * p.dpi / MM_PER_INCH:
            continue
        region = gray_ink[:, x0:x0 + a.shape[1]]
        ink = float(region[a > 0.5].mean()) if (a > 0.5).any() else 0.0
        srgb, a, _ = S.bend(srgb, a, p, rng)
        piece_bgr, _ = S.scan_piece(srgb, a, p, rng)
        out.append((k, np.ascontiguousarray(piece_bgr[..., ::-1]), ink))
    return out


# ------------------------------------------------------------------ wider training distribution (v2)
# EdgeNet v2 caches: on top of random_params, every physical knob of the
# shredder (S.SPREAD_KEYS, incl. scan lighting, colour cast, end raggedness and
# edge yellowing, which random_params leaves at their defaults) is drawn per page
# within x/÷(1 + s), s from `spreads`; and a share of pages gets the realistic
# damage of model1_reassembly/docs/damage_model.md (stamps, signatures, stains, wrinkles, creases,
# fold-overs, torn strips). Geometry: band index 0 is the page-bottom end of a
# strip (pieces are rotated 90° clockwise), so whatever a fold or tear removes is
# put back as blank band columns (`geom`), keeping strip k and k + 1 aligned for
# the positive pairs; the hidden span is then simply blank, as the model meets it.

DAMAGE_TRAIN = dict(stamp=0.7, signature=0.6, stain=0.15, wrinkle=0.3, crease=0.15, fold=0.08, tear=0.08)


def _page_overlays(img: np.ndarray, rng: np.random.Generator, px_mm: float, d: dict) -> None:
    h, w = img.shape[:2]
    if rng.random() < d["stain"]:
        for _ in range(int(rng.integers(1, 3))):
            s = S.make_stain(rng, px_mm)
            S.overlay(img, s, (150, 105, 55), int(rng.uniform(-s.shape[1] / 2, w - s.shape[1] / 2)),
                      int(rng.uniform(-s.shape[0] / 2, h - s.shape[0] / 2)))
    if rng.random() < d["signature"]:
        sg = S.make_signature(rng, px_mm)
        ink = S.INKS["pen_blue"] if rng.random() < 0.8 else S.INKS["black"]
        S.overlay(img, sg, ink, int(rng.uniform(0.2, 0.8) * w - sg.shape[1] / 2),
                  int(rng.uniform(0.1, 0.9) * h - sg.shape[0] / 2))
    if rng.random() < d["stamp"]:
        stp = S.make_stamp(rng, px_mm)
        ink = S.INKS["blue"] if rng.random() < 0.6 else S.INKS["violet"]
        S.overlay(img, stp, ink, int(rng.uniform(0.15, 0.85) * w - stp.shape[1] / 2),
                  int(rng.uniform(0.1, 0.9) * h - stp.shape[0] / 2))


def shred_page_wide(page: np.ndarray, rng: np.random.Generator, spreads: tuple[float, ...] = (0.25, 0.8),
                    damage_share: float = 0.4, damage: dict | None = None, base: S.Params | None = None,
                    profile_r: float | None = None):
    """Like shred_page, with the wider parameter draw and optional damage.

    With base and profile_r, each page is shredded with its own shredder profile around base
    (shredder.draw_profile: every SPREAD_KEYS knob within x/÷ profile_r) instead of random_params.
    Returns [(k, piece RGB, ink, geom)], geom = {"pad": px of blank to put before
    band index 0, "insert": (band index, px) or None}, and the page's info dict."""
    d = damage or DAMAGE_TRAIN
    prof = None if base is None else S.draw_profile(rng, profile_r)
    p = random_params(rng) if base is None else S.apply_profile(base, prof, 0.0)
    s = float(rng.choice(spreads)) if spreads else 0.0
    if s > 0:
        p = S.spread(replace(p, param_spread=s), rng)
    if p.blur_max < p.blur_min:
        p = replace(p, blur_max=p.blur_min)
    damaged = bool(rng.random() < damage_share)
    rgb = page if page.ndim == 3 else np.repeat(page[..., None], 3, axis=2)
    rgb = vary_page(rgb, rng)
    gray = rgb.mean(axis=2)
    tint = np.clip(np.array([0.995, 0.985, 0.96]) + rng.normal(0, 0.012, 3), 0.9, 1.0)
    gray_ink = gray < S.INK_LEVEL
    img = paper(rgb, tint, rng).astype(np.float32)
    px_mm = p.dpi / MM_PER_INCH
    if damaged:
        _page_overlays(img, rng, px_mm, d)
    h, w = img.shape[:2]
    cuts = S.page_cuts(w, h, gray_ink, p, rng)
    lines = [None] + [c.line for c in cuts] + [None]
    out = []
    counts = {"spread": s, "damaged": damaged, "fold": 0, "tear": 0, "wrinkle": 0, "crease": 0}
    if prof is not None:
        counts["profile"] = {k: round(v, 4) for k, v in prof.items()}
    for k in range(len(cuts) + 1):
        srgb, a, x0, _ = S.strip_rgba(img, lines[k], lines[k + 1], p, rng)
        if (a > 0.5).sum(axis=1).mean() < 0.8 * p.dpi / MM_PER_INCH:
            continue
        region = gray_ink[:, x0:x0 + a.shape[1]]
        ink = float(region[a > 0.5].mean()) if (a > 0.5).any() else 0.0
        srgb, a, _ = S.bend(srgb, a, p, rng)
        geom = {"pad": 0, "insert": None}
        if damaged:
            if rng.random() < d["wrinkle"]:
                srgb, a = S.wrinkle(srgb, a, float(rng.uniform(0.3, 1.0)), rng)
                counts["wrinkle"] += 1
            if rng.random() < d["fold"]:
                hh = a.shape[0]
                srgb, a, info = S.fold(srgb, a, rng, px_mm)
                counts["fold"] += 1
                if info["kind"] == "end_fold" and info["end"] == "finish":
                    geom["pad"] = int(info["occluded_px"])
                elif info["kind"] == "pleat":
                    geom["insert"] = (int(a.shape[0] - info["at_px"]), int(info["occluded_px"]))
            if rng.random() < d["crease"]:
                S.creases(srgb, rng, int(rng.integers(1, 4)))
                counts["crease"] += 1
            if rng.random() < d["tear"] and geom["insert"] is None:
                hh = a.shape[0]
                segs = S.tear(srgb, a, rng, px_mm, int(rng.integers(2, 5)))
                if len(segs) > 1:
                    srgb, a, r0, r1 = segs[int(rng.integers(len(segs)))]
                    geom["pad"] += int(hh - r1)
                    counts["tear"] += 1
        piece_bgr, _ = S.scan_piece(srgb, a, p, rng)
        out.append((k, np.ascontiguousarray(piece_bgr[..., ::-1]), ink, geom))
    return out, counts


def apply_geom(band: np.ndarray, geom: dict) -> np.ndarray:
    """Put the length a fold or tear removed back as blank columns (see above)."""
    if geom.get("insert"):
        at, n = geom["insert"]
        at = int(np.clip(at, 0, band.shape[1]))
        band = np.concatenate([band[:, :at], np.zeros((band.shape[0], n), band.dtype), band[:, at:]], axis=1)
    if geom.get("pad"):
        band = np.concatenate([np.zeros((band.shape[0], geom["pad"]), band.dtype), band], axis=1)
    return band

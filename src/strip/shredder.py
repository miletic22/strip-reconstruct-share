"""Cut PDF pages into vertical strips the way a strip-cut shredder does, then "scan"
each strip, and write a dataset in the contract.

    python -m strip.shredder <pdf or dir> <out_dataset> [--preset 4mm|5.8mm|6mm] [options]

A shredder's cutters run down the length of the page, so every cut crosses every
text line (unlike a guillotine stack, see generate.py). Physical effects modelled,
each with its own knob (all lengths in output pixels at `dpi` unless named _mm):

  geometry   fixed blade pitch with a small per-strip width jitter; the page enters
             at a random lateral offset (partial first/last strips) and slightly
             skewed (all cuts on a page parallel); slow cutter wander
  fray       both edges of a cut share a complementary tear line (fray_shared_px);
             each side also loses fibres on its own (fray_loss_*), with occasional
             notches (torn-out bites) and short protruding whiskers
  ink        toner flakes off within ink_band_px of the cut (ink_loss), is dragged
             along the cut (smear_px), and crushed fibres darken the edge (crush_dark)
  curl/bow   the strip lies bent on the glass: a parabolic bow plus a slow wave,
             darkening where the curled edge lifts (curl_shade)
  stretch    small lengthwise stretch or shrink of each strip
  ends       ragged page ends; sometimes a torn-off corner or a few mm missing
  scan       per-piece skew, lighting gain/offset/gradient, colour cast, blur,
             sensor noise, scanner JPEG; then the piece is segmented from the
             backing by a threshold on the blurred coverage and painted with
             generate.BACKING_RGB, as the converters for D1-D3 and
             datasets/physical_scans.py do
  handling   180 degree flips, dropped strips, several strips per flatbed image
             (per_scan > 1: pieces are cut out of the flatbed images by
             physical_scans.segment_scan, so segmentation is part of the test)

Every piece is rotated 90 degrees clockwise, as in datasets/_ufes.py, so the
left-to-right strip order of the page runs top-to-bottom. Ground truth y_top /
y_bottom are mean cut x positions in page pixels. Cut kinds: "text" when the cut
line crosses ink, "sparse" when it crosses only a little, "blank" otherwise; the
exact ink fraction along every cut is in cuts.json (evaluator-only, like
ground_truth.json). Blank strips are kept by default (a real shredder keeps the
margins); --drop-blank drops them like the published protocol.

Training data from a small page pool: vary --seed, --strip-mm and the degradations,
and use --relayout-prob to re-typeset a page's text layer (Cyrillic and Latin) in a
system font with jittered size, leading and margins. Real layouts stay the test.

Test sets should not sit at the centre of the training distribution: --param-spread s
draws every physical knob (SPREAD_KEYS) per page within x/÷(1 + s) of its value.
Training sets use s = 0.25, test sets s = 0.6 (plus their own seeds).

Damage (model1_reassembly/docs/damage_model.md): --damage realistic switches on a mix (DAMAGE_PRESETS);
each knob can also be set on its own (missing strips in runs, torn strips, fold-overs
and creases, stamps and signatures, stains, wrinkles, photocopy twins, pages fed
sideways, overlapping/truncated strips and phone capture on flatbed sheets, mixed
shredder widths, junk). ground_truth.json gains four top-level keys that
GroundTruth.load ignores, so the contract and every reader are unchanged:
  "damage"        piece id -> what happened to that piece, e.g.
                  {"stamp": 0.12, "fold": {"kind": "end_fold", "occluded_frac": 0.06},
                   "torn": {"segment": 1, "n_segments": 3, "y0_px": 812, "y1_px": 1790,
                            "strip_index": 14, "anchor": false}, "capture": "phone"}
                  (stamp/signature/stain: share of the strip's area under that ink)
  "damage_pages"  page id -> page-level damage (stamp, signature, stain, sideways,
                  duplicate_of, strip_mm when another shredder was used)
  "segments"      anchor piece id -> all fragments of a torn strip with their
                  y range along the strip (strip pixels, ~page pixels)
  "damage_preset" the --damage name
Torn strips: the longest fragment stands for the strip in its page's strip_ids;
every other fragment is a one-piece pseudo page "<page>#frag<k>.<i>", so the
current evaluator scores strip adjacency through the anchors and fragment-level
scoring can be added from "segments". Photocopy twins are pages "<page>#copy";
distractors are one-piece pages "_junk/<id>" with doc_id "_junk".

Defaults are the calibrated ones (model1_reassembly/single_page/calibrate_shredder.py, against real
S-CDIP strips); the calibration report is in runs/calibrate_shredder.json.
"""

from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from scipy.ndimage import gaussian_filter1d

from .contract import CONTRACT_VERSION, GroundTruth, PageTruth, PieceTruth
from .generate import BACKING_RGB, INK_LEVEL, MM_PER_INCH, paper

PAD = 30
PRESETS = {"4mm": 4.0, "5.8mm": 5.8, "6mm": 6.0}
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
RELAYOUT_FONTS = ["Times New Roman.ttf", "Arial.ttf", "Georgia.ttf", "Verdana.ttf", "Tahoma.ttf",
                  "Courier New.ttf"]
SCAN_BACKINGS = {"blue": BACKING_RGB, "black": (12, 12, 14), "white": (238, 238, 236)}


@dataclass
class Params:
    dpi: int = 300
    strip_mm: float = 4.0            # blade pitch
    width_jitter: float = 0.035      # per-strip width sd, fraction of the pitch
    feed_skew_deg: float = 0.35      # page fed at an angle (sd); all cuts on a page parallel
    wander_px: float = 0.4           # slow cutter wander of each cut line (sd)
    # fray and tearing
    fray_shared_px: float = 0.8      # complementary tear line shared by both sides (sd)
    fray_shared_len: float = 40.0    # its correlation length along the cut
    fray_loss_px: float = 0.7        # fibre loss per side, slow component (mean depth)
    fray_loss_len: float = 250.0
    fray_mid_px: float = 1.8         # torn-fibre roughness (sd): a random walk with a 1/f^2 spectrum
    fray_mid_len: float = 40.0       # ... that flattens beyond this many px
    fray_var: float = 0.35            # edge-to-edge spread of roughness (log-sd of a per-edge factor)
    fray_hf_px: float = 0.6         # pixel-scale jaggedness (sd)
    notch_rate: float = 6.0          # torn-out bites per 100 mm of edge
    notch_depth_px: float = 3.0
    notch_width_px: float = 10.0     # largest notch half-width (sd of the bite, px)
    whisker_px: float = 0.5          # protruding fibres (max length)
    # ink at the cut
    ink_band_px: float = 2.5
    ink_loss: float = 0.9
    smear_px: float = 1.2
    crush_dark: float = 0.02
    edge_yellow: float = 0.35         # cut fibres look yellowish: blue loss at the edge (fraction)
    edge_yellow_px: float = 2.5      # its depth
    edge_var: float = 0.5            # strip-to-strip spread of ink loss, crush and yellowing (log-sd)
    # curl, bow, stretch, ends
    bow_px: float = 8.0              # parabolic bow over the strip length (sd)
    wave_px: float = 1.0             # slow waviness (sd)
    curl_shade: float = 0.03         # darkening of the lifted edges
    stretch_sd: float = 0.004
    end_ragged_px: float = 2.0
    end_crop_prob: float = 0.15      # chance an end lost a torn-off piece
    end_crop_mm: float = 6.0
    # scan
    skew_deg: float = 0.6            # uniform in +-skew_deg
    scan_backing: str = "blue"       # what is behind the strips on the glass
    edge_shadow: float = 0.03        # shadow of the paper edge on the backing
    white_gain: float = 1.03          # mean exposure gain (scanners push paper close to 255)
    light_gain_sd: float = 0.008
    light_offset_sd: float = 1.0
    light_grad: float = 0.01         # brightness gradient along the strip
    colour_shift_sd: float = 0.004
    chroma_shift_px: float = 0.2     # red/blue sensor misregistration across the scan (colour fringes)
    blur_min: float = 0.4
    blur_max: float = 0.6
    noise_sigma: float = 7.0
    scan_jpeg_min: int = 92
    scan_jpeg_max: int = 97
    seg_thresh_min: float = 0.88     # segmentation threshold on blurred coverage
    seg_thresh_max: float = 0.95
    jpeg_quality: int = 95           # quality of the written pieces (converters use 95)
    # handling
    flip_prob: float = 0.0
    drop_frac: float = 0.0
    drop_blank: bool = False
    per_scan: int = 1                # strips per flatbed image; 1 = one piece per scan
    backs: bool = False              # also print, cut and scan back-side position codes
    show_through: float = 0.0        # how much the back's print darkens the front (with backs or duplex)
    duplex: bool = False             # printed on both sides: the next page of the same document is on the
                                     # back; both sides of every strip are scanned (pieces_back/)
    relayout_prob: float = 0.0       # re-typeset the page's text layer in a system font
    paper_stocks: int = 3
    paper_tint: float = 0.3          # scales how far paper stocks are from neutral white
    param_spread: float = 0.0        # per-page draw of the physical knobs within x/÷(1 + spread)
    # damage (model1_reassembly/docs/damage_model.md); --damage realistic sets a mix
    drop_run_frac: float = 0.0       # share of dropped strips lost in runs of 2-5 neighbours
    tear_prob: float = 0.0           # strip torn across into 2-4 pieces
    fold_prob: float = 0.0           # end folded over / pleat hiding a span
    crease_prob: float = 0.0
    wrinkle_prob: float = 0.0        # compaction wrinkles
    stamp_prob: float = 0.0          # round official stamp (pečat) per page
    signature_prob: float = 0.0
    stain_prob: float = 0.0
    duplicate_prob: float = 0.0      # a photocopy twin of the page is shredded too
    sideways_prob: float = 0.0       # page fed sideways: cuts run along the text lines
    overlap_prob: float = 0.0        # flatbed: strip laid touching/overlapping its neighbour
    truncate_prob: float = 0.0       # flatbed: strip runs off the glass
    phone_prob: float = 0.0          # flatbed sheet captured by phone (perspective, uneven light)
    mixed_widths: str = ""           # e.g. "5.8,6": other shredders in the same bag
    mixed_prob: float = 0.0          # share of documents that went through one of them
    junk_frac: float = 0.0           # distractor pieces per real strip
    max_pages_per_doc: int | None = None
    seed: int = 0


# ----------------------------------------------------------------------------- pages

def render(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def relayout(page: pymupdf.Page, rng: np.random.Generator) -> pymupdf.Document:
    """Re-typeset the page's text blocks in a system font with jittered size, leading,
    and margins; ruled lines and boxes are redrawn. Returns a one-page document."""
    font_file = FONT_DIR / RELAYOUT_FONTS[rng.integers(len(RELAYOUT_FONTS))]
    out = pymupdf.open()
    r = page.rect
    new = out.new_page(width=r.width, height=r.height)
    font_name = "F0"
    new.insert_font(fontname=font_name, fontfile=str(font_file))
    scale = rng.uniform(0.92, 1.08)
    dx, dy = rng.uniform(-15, 15), rng.uniform(-15, 15)
    sx = rng.uniform(0.95, 1.03)
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        lines = ["".join(s["text"] for s in ln["spans"]) for ln in blk["lines"]]
        text = "\n".join(lines).strip()
        if not text:
            continue
        sizes = [s["size"] for ln in blk["lines"] for s in ln["spans"]]
        size = float(np.median(sizes)) * scale
        x0, y0, x1, y1 = blk["bbox"]
        rect = pymupdf.Rect(x0 * sx + dx, y0 + dy, x1 * sx + dx + 0.25 * (x1 - x0), y1 + dy + 2 * size)
        rect = rect & pymupdf.Rect(5, 5, r.width - 5, r.height - 5)
        if rect.is_empty:
            continue
        align = int(rng.choice([0, 0, 0, 3])) if len(lines) > 1 else 0
        lh = rng.uniform(1.05, 1.3)
        for _ in range(6):
            rc = new.insert_textbox(rect, text, fontname=font_name, fontsize=size, align=align,
                                    lineheight=lh)
            if rc >= 0:
                break
            size *= 0.9
    shape = new.new_shape()
    n = 0
    for d in page.get_drawings():
        for item in d["items"]:
            if item[0] == "l":
                p0, p1 = item[1], item[2]
                shape.draw_line((p0.x * sx + dx, p0.y + dy), (p1.x * sx + dx, p1.y + dy)); n += 1
            elif item[0] == "re":
                q = item[1]
                shape.draw_rect(pymupdf.Rect(q.x0 * sx + dx, q.y0 + dy, q.x1 * sx + dx, q.y1 + dy)); n += 1
        if n:
            fill = d.get("fill")
            shape.finish(color=d.get("color") or (0, 0, 0), fill=fill, width=d.get("width") or 0.5)
            n = 0
    shape.commit()
    return out


# ----------------------------------------------------------------------------- noise

def smooth(n: int, length: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance noise with correlation length `length` samples."""
    z = rng.normal(0, 1, n + int(6 * length))
    if length > 0.5:
        z = gaussian_filter1d(z, length)
    z = z[int(3 * length):int(3 * length) + n]
    return z / (z.std() + 1e-9)


def ou(n: int, tau: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance Ornstein-Uhlenbeck path: a random walk (1/f^2 spectrum) that
    forgets over `tau` samples, like a torn edge."""
    rho = np.exp(-1.0 / max(tau, 1e-3))
    z = rng.normal(0, np.sqrt(1 - rho ** 2), n + int(3 * tau))
    from scipy.signal import lfilter
    x = lfilter([1.0], [1.0, -rho], z)[int(3 * tau):]
    return x / (x.std() + 1e-9)


def loss_profile(n: int, p: Params, rng: np.random.Generator) -> np.ndarray:
    """Inward fibre loss along one edge (>= -whisker_px; positive = paper missing)."""
    slow = p.fray_loss_px * np.exp(0.6 * smooth(n, p.fray_loss_len, rng) - 0.18)
    amp = np.exp(rng.normal(0, p.fray_var)) if p.fray_var > 0 else 1.0
    d = amp * (slow + p.fray_mid_px * ou(n, p.fray_mid_len, rng)) + p.fray_hf_px * rng.normal(0, 1, n)
    k = rng.poisson(p.notch_rate * n / (100 * p.dpi / MM_PER_INCH))
    y = np.arange(n)
    for _ in range(k):
        # bites are heavy-tailed: many small ones, a few long shallow scallops
        c, s = rng.uniform(0, n), np.exp(rng.uniform(np.log(2), np.log(max(2.5, p.notch_width_px))))
        d += amp * np.exp(rng.normal(-0.2, 0.6)) * p.notch_depth_px * np.exp(-0.5 * ((y - c) / s) ** 2)
    # whiskers: short runs where fibres stick out past the cut
    k = rng.poisson(3 * n / 1000)
    for _ in range(k):
        c, s = int(rng.uniform(0, n)), int(rng.integers(1, 4))
        d[max(0, c - s):c + s] = -rng.uniform(0.3, 1.0) * p.whisker_px
    return np.maximum(d, -p.whisker_px)


# ----------------------------------------------------------------------------- cutting

@dataclass
class Cut:
    line: np.ndarray        # x of the cut for every row (page px)
    kind: str
    ink: float


def cut_kind(ink: float) -> str:
    return "text" if ink >= 0.01 else "sparse" if ink > 0.0 else "blank"


def page_cuts(w: int, h: int, gray_ink: np.ndarray, p: Params, rng: np.random.Generator) -> list[Cut]:
    """Parallel cut lines across one page."""
    px_mm = p.dpi / MM_PER_INCH
    pitch = p.strip_mm * px_mm
    slope = np.tan(np.radians(rng.normal(0, p.feed_skew_deg)))
    y = np.arange(h)
    cuts, x = [], rng.uniform(0.15, 1.0) * pitch
    while x < w - 0.15 * pitch:
        line = x + slope * (y - h / 2) + p.wander_px * smooth(h, 400, rng)
        line += p.fray_shared_px * ou(h, p.fray_shared_len, rng)
        xi = np.clip(np.round(line).astype(int), 0, w - 1)
        band = np.stack([gray_ink[y, np.clip(xi + o, 0, w - 1)] for o in (-1, 0, 1)]).max(axis=0)
        ink = float(band.mean())
        cuts.append(Cut(line, cut_kind(ink), ink))
        x += pitch * (1 + rng.normal(0, p.width_jitter))
    return cuts


def strip_rgba(img: np.ndarray, left: np.ndarray | None, right: np.ndarray | None,
               p: Params, rng: np.random.Generator, back: np.ndarray | None = None):
    """Cut one strip out of a page (vertical frame). Returns (rgb, alpha, x0, back_rgb)."""
    h, w = img.shape[:2]
    lo = np.zeros(h) + 0.3 * np.abs(rng.normal(0, 1, h)) if left is None else left + loss_profile(h, p, rng)
    hi = np.full(h, float(w)) - 0.3 * np.abs(rng.normal(0, 1, h)) if right is None else right - loss_profile(h, p, rng)
    m = int(np.ceil(p.whisker_px)) + 4
    x0 = max(0, int(np.floor(lo.min())) - m)
    x1 = min(w, int(np.ceil(hi.max())) + m)
    xs = np.arange(x0, x1)[None, :] + 0.5
    a = np.clip(xs - lo[:, None], 0, 1) * np.clip(hi[:, None] - xs, 0, 1)
    rgb = img[:, x0:x1].copy()
    brgb = None if back is None else back[:, x0:x1].copy()

    # paper beyond the cut line (whiskers, complementary tear) carries no ink
    paper_white = np.percentile(rgb.reshape(-1, 3), 90, axis=0) if rgb.size else np.full(3, 250.0, np.float32)
    outside = np.zeros_like(a, bool)
    if left is not None:
        outside |= xs < left[:, None]
    if right is not None:
        outside |= xs > right[:, None]
    rgb[outside] = paper_white

    # ink loss, smear and crushed fibres near the cut
    e = np.minimum(xs - lo[:, None], hi[:, None] - xs)
    if left is None:
        e = np.where(xs - lo[:, None] < hi[:, None] - xs, 1e3, e)
    if right is None:
        e = np.where(hi[:, None] - xs <= xs - lo[:, None], 1e3, e)
    near = np.exp(-np.maximum(e, 0) / max(p.ink_band_px, 1e-3))
    ev = np.exp(rng.normal(0, p.edge_var, 3)) if p.edge_var > 0 else np.ones(3)
    for side in (rgb, brgb):
        if side is None:
            continue
        if p.smear_px > 0:
            sm = gaussian_filter1d(side, p.smear_px, axis=0)
            side += (np.minimum(sm, side) - side) * near[..., None] * 0.8
        loss = min(1.0, p.ink_loss * ev[0]) * np.clip(0.5 + 0.5 * smooth(h, 6, rng), 0, 1)[:, None] * near
        side += (paper_white[None, None, :] - side) * loss[..., None] * (side.mean(axis=2, keepdims=True) < 200)
        side *= (1 - p.crush_dark * ev[1] * np.exp(-np.maximum(e, 0) / 1.0))[..., None]
        if p.edge_yellow > 0:
            yl = min(0.9, p.edge_yellow * ev[2]) * np.exp(-np.maximum(e, 0) / max(p.edge_yellow_px, 1e-3))
            side[..., 2] *= 1 - yl
            side[..., 1] *= 1 - 0.25 * yl
    return rgb, a.astype(np.float32), x0, brgb


def bend(rgb: np.ndarray, a: np.ndarray, p: Params, rng: np.random.Generator,
         back: np.ndarray | None = None):
    """Lengthwise stretch, bow and wave, ragged/cropped ends, curl shading."""
    h, w = a.shape
    s = 1 + rng.normal(0, p.stretch_sd)
    ho = int(round(h * s))
    yo = np.arange(ho, dtype=np.float32)
    t = yo / max(ho - 1, 1)
    bow = rng.normal(0, p.bow_px) * 4 * t * (1 - t) + p.wave_px * smooth(ho, 250, rng)
    margin = int(np.ceil(np.abs(bow).max())) + 2
    wo = w + 2 * margin
    mx = np.arange(wo, dtype=np.float32)[None, :] - margin - bow[:, None].astype(np.float32)
    my = np.repeat((yo / s)[:, None], wo, axis=1).astype(np.float32)
    mx = np.ascontiguousarray(np.broadcast_to(mx, (ho, wo)))

    def warp(x, border):
        return cv2.remap(x, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)

    rgb2 = warp(rgb, (0, 0, 0))
    a2 = warp(a, 0)
    b2 = None if back is None else warp(back, (0, 0, 0))

    # ends: ragged, sometimes a torn-off piece
    xs = np.arange(wo)
    px_mm = p.dpi / MM_PER_INCH
    for end in (0, 1):
        prof = np.abs(p.end_ragged_px * smooth(wo, 6, rng))
        if rng.random() < p.end_crop_prob:
            depth = rng.uniform(0.2, 1.0) * p.end_crop_mm * px_mm
            tilt = rng.uniform(-1, 1)
            prof += np.clip(depth * (1 + tilt * (xs - wo / 2) / wo), 0, None)
        rows = yo[:, None] if end == 0 else (ho - 1 - yo)[:, None]
        a2 *= np.clip(rows - prof[None, :], 0, 1)
    # curl: lifted edges catch less light
    if p.curl_shade > 0:
        cols = (a2 > 0.5)
        left = np.argmax(cols, axis=1)
        right = wo - 1 - np.argmax(cols[:, ::-1], axis=1)
        d = np.minimum(xs[None, :] - left[:, None], right[:, None] - xs[None, :]).clip(0)
        shade = 1 - p.curl_shade * np.exp(-d / 6.0)
        rgb2 *= shade[..., None]
        if b2 is not None:
            b2 *= shade[..., None]
    return rgb2, a2, b2


# ----------------------------------------------------------------------------- scanning

def scan_look(rng: np.random.Generator, p: Params) -> dict:
    return {"gain": p.white_gain + rng.normal(0, p.light_gain_sd), "offset": rng.normal(0, p.light_offset_sd),
            "cast": 1 + rng.normal(0, p.colour_shift_sd, 3), "grad": rng.uniform(-p.light_grad, p.light_grad),
            "blur": rng.uniform(p.blur_min, p.blur_max),
            "jpeg": int(rng.integers(p.scan_jpeg_min, p.scan_jpeg_max + 1)),
            "thresh": rng.uniform(p.seg_thresh_min, p.seg_thresh_max)}


def compose(rgb: np.ndarray, a: np.ndarray, bg: np.ndarray, p: Params) -> np.ndarray:
    """Paper over the backing, with a soft shadow of the paper edge on the backing."""
    out = bg[None, None, :] * (1 - a[..., None]) + rgb * a[..., None]
    if p.edge_shadow > 0:
        sh = cv2.GaussianBlur(a, (0, 0), 2.0)
        sh = np.roll(sh, 2, axis=1)
        out *= (1 - p.edge_shadow * sh * (1 - a))[..., None]
    return out


def scan_image(img: np.ndarray, look: dict, p: Params, rng: np.random.Generator) -> np.ndarray:
    """Lighting, blur, noise and the scanner's JPEG for a whole scan (float RGB in, uint8 RGB out)."""
    h = img.shape[0]
    ramp = 1 + look["grad"] * np.linspace(-1, 1, h, dtype=np.float32)[:, None, None]
    out = img * look["gain"] * look["cast"][None, None, :] * ramp + look["offset"]
    out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), look["blur"])
    if p.chroma_shift_px > 0:   # colour channels of a line sensor sampled slightly apart
        for ch, sgn in ((0, 0.5), (2, -0.5)):
            m = np.float32([[1, 0, sgn * p.chroma_shift_px], [0, 1, 0]])
            out[..., ch] = cv2.warpAffine(np.ascontiguousarray(out[..., ch]), m, out.shape[1::-1],
                                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out += rng.normal(0, p.noise_sigma, out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, look["jpeg"]])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]


def rotate_skew(x: np.ndarray, deg: float, border) -> np.ndarray:
    h, w = x.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(rot[0, 0]), abs(rot[0, 1])
    nw, nh = int(h * sin + w * cos) + 1, int(h * cos + w * sin) + 1
    rot[0, 2] += nw / 2 - w / 2
    rot[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(x, rot, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=border)


def to_piece(rgb_u8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Segmented strip (vertical frame, RGB) -> contract piece (BGR, painted, padded, rotated)."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    out = rgb_u8[y0:y1, x0:x1, ::-1].copy()
    out[~mask[y0:y1, x0:x1]] = BACKING_RGB[::-1]
    out = cv2.copyMakeBorder(out, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=BACKING_RGB[::-1])
    return cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)


def scan_piece(rgb: np.ndarray, a: np.ndarray, p: Params, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """One strip alone on the glass, scanned and segmented. Returns (BGR piece, skew)."""
    bg = np.array(SCAN_BACKINGS[p.scan_backing], np.float32)
    m = 12
    rgb = cv2.copyMakeBorder(rgb, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    a = cv2.copyMakeBorder(a, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    skew = float(rng.uniform(-p.skew_deg, p.skew_deg))
    rgb = rotate_skew(rgb, skew, (0, 0, 0))
    a = rotate_skew(a, skew, 0)
    look = scan_look(rng, p)
    scanned = scan_image(compose(rgb, a, bg, p), look, p, rng)
    cover = cv2.GaussianBlur(a, (0, 0), look["blur"])
    mask = cover > look["thresh"]
    mask = keep_largest(mask)
    return to_piece(scanned, mask), skew


def keep_largest(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


# ----------------------------------------------------------------------------- damage
# Real-world damage (model1_reassembly/docs/damage_model.md). Every option is off by default; --damage
# realistic switches on a plausible mix. What happened to each piece is recorded in
# ground_truth.json under "damage" (piece id -> dict), "damage_pages" (page id -> dict)
# and "segments" (torn strips), next to the contract's own keys, which
# GroundTruth.load ignores, so every existing reader keeps working.

DAMAGE_PRESETS = {
    "none": {},
    "realistic": dict(
        drop_frac=0.08, drop_run_frac=0.5, flip_prob=0.5,
        tear_prob=0.05, fold_prob=0.03, crease_prob=0.10, wrinkle_prob=0.25,
        stamp_prob=0.7, signature_prob=0.6, stain_prob=0.10, duplicate_prob=0.05, sideways_prob=0.03,
        per_scan=8, overlap_prob=0.03, truncate_prob=0.02, phone_prob=0.15,
        mixed_widths="5.8,6", mixed_prob=0.15, junk_frac=0.02),
}

# physical knobs that --param-spread draws per page (test sets: off the training centre)
SPREAD_KEYS = ["width_jitter", "feed_skew_deg", "wander_px", "fray_shared_px", "fray_loss_px", "fray_mid_px",
               "fray_hf_px", "notch_rate", "notch_depth_px", "whisker_px", "ink_band_px", "ink_loss", "smear_px",
               "crush_dark", "edge_yellow", "bow_px", "wave_px", "curl_shade", "stretch_sd", "end_ragged_px",
               "skew_deg", "edge_shadow", "light_gain_sd", "light_offset_sd", "light_grad", "colour_shift_sd",
               "chroma_shift_px", "blur_min", "blur_max", "noise_sigma"]

STAMP_TOP = ["РЕПУБЛИКА СРБИЈА", "REPUBLIKA SRBIJA", "РЕПУБЛИКА СРБИЈА • НАРОДНА СКУПШТИНА",
             "РЕПУБЛИКА СРБИЈА • ГРАД КРАЉЕВО", "РЕПУБЛИКА СРБИЈА • ГРАД ЧАЧАК", "РЕПУБЛИКА СРБИЈА • ГРАД ВРАЊЕ",
             "МИНИСТАРСТВО ФИНАНСИЈА", "OPŠTINSKA UPRAVA • GRAD PANČEVO", "КАНЦЕЛАРИЈА ЗА ЈАВНЕ НАБАВКЕ",
             "JAVNO PREDUZEĆE • PUTEVI SRBIJE", "ГРАДСКА УПРАВА • ОДЕЉЕЊЕ ЗА ФИНАНСИЈЕ"]
STAMP_MID = ["БЕОГРАД", "КРАЉЕВО", "ЧАЧАК", "ВРАЊЕ", "PANČEVO", "НОВИ САД", "НИШ"]
INKS = {"blue": (40, 70, 170), "violet": (95, 50, 150), "black": (35, 35, 40), "pen_blue": (25, 45, 140)}


def _font(size: int, name: str = "Arial.ttf"):
    from PIL import ImageFont
    return ImageFont.truetype(str(FONT_DIR / name), max(6, int(size)))


def make_stamp(rng: np.random.Generator, px_mm: float, top: str | None = None, mid: str | None = None,
               shield: bool = True) -> np.ndarray:
    """A round official stamp (pečat): two rings, text around, a shield and a city in
    the middle. Returns ink coverage in [0, 1]. `top`/`mid` override the random texts
    (for published figures use a clearly fictional text and shield=False)."""
    from PIL import Image, ImageDraw
    D = int(rng.uniform(30, 40) * px_mm)
    S = D + 40
    im = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(im)
    c, R = S / 2, D / 2
    lw = max(3, int(0.45 * px_mm * rng.uniform(0.8, 1.3)))
    dr.ellipse([c - R, c - R, c + R, c + R], outline=255, width=lw)
    r2 = R * rng.uniform(0.62, 0.7)
    dr.ellipse([c - r2, c - r2, c + r2, c + r2], outline=255, width=max(2, lw // 2))
    text = str(rng.choice(STAMP_TOP)) if top is None else top
    fs = int((R - r2) * 0.6)
    font = _font(fs)
    rt = (R + r2) / 2
    span = 2 * np.pi * min(0.93, 0.05 + 0.055 * len(text))
    a0 = -np.pi / 2 - span / 2
    for i, ch in enumerate(text):
        ang = a0 + span * (i + 0.5) / len(text)
        tile = Image.new("L", (fs * 2, fs * 2), 0)
        ImageDraw.Draw(tile).text((fs, fs), ch, fill=255, font=font, anchor="mm")
        tile = tile.rotate(-np.degrees(ang) - 90, resample=Image.BILINEAR)
        im.paste(255, (int(c + rt * np.cos(ang) - fs), int(c + rt * np.sin(ang) - fs)), tile)
    # shield and city in the centre
    sw = r2 * 0.45
    pts = [(c - sw / 2, c - r2 * 0.55), (c + sw / 2, c - r2 * 0.55), (c + sw / 2, c - r2 * 0.1),
           (c, c + r2 * 0.12), (c - sw / 2, c - r2 * 0.1)]
    if shield:
        dr.polygon(pts, outline=255, width=max(2, lw // 2))
        dr.line([(c, c - r2 * 0.5), (c, c + r2 * 0.05)], fill=255, width=max(1, lw // 3))
        dr.line([(c - sw * 0.35, c - r2 * 0.3), (c + sw * 0.35, c - r2 * 0.3)], fill=255, width=max(1, lw // 3))
    dr.text((c, c + (r2 * 0.4 if shield else 0)), str(rng.choice(STAMP_MID)) if mid is None else mid,
            fill=255, font=_font(r2 * (0.22 if shield else 0.3)), anchor="mm")
    im = im.rotate(rng.uniform(0, 360), resample=Image.BILINEAR)
    a = np.asarray(im, np.float32) / 255
    # uneven pressure: weak arcs and gaps
    press = np.clip(0.75 + 0.35 * cv2.GaussianBlur(rng.normal(0, 1, a.shape).astype(np.float32), (0, 0), D / 8)
                    * (D / 8) ** 0.5 * 2, 0.15, 1.0)
    speck = cv2.GaussianBlur(rng.random(a.shape).astype(np.float32), (0, 0), 1.2) > 0.42
    return a * press * (0.6 + 0.4 * speck) * rng.uniform(0.7, 0.95)


def make_signature(rng: np.random.Generator, px_mm: float) -> np.ndarray:
    """A handwritten signature: a looping pen stroke. Returns ink coverage."""
    from PIL import Image, ImageDraw
    W, H = int(rng.uniform(40, 70) * px_mm), int(rng.uniform(10, 20) * px_mm)
    im = Image.new("L", (W + 40, H + 40), 0)
    dr = ImageDraw.Draw(im)
    n = 600
    t = np.linspace(0, 1, n)
    loops = rng.uniform(4, 10)
    x = 20 + t * W + 0.06 * W * np.sin(2 * np.pi * loops * t + rng.uniform(0, 6))
    env = 0.5 + 0.5 * np.sin(np.pi * t) * rng.uniform(0.6, 1.0)
    y = 20 + H / 2 + env * H / 2 * np.sin(2 * np.pi * loops * t * rng.uniform(0.9, 1.1) + rng.uniform(0, 6)) \
        - t * H * rng.uniform(-0.3, 0.3)
    width = int(rng.integers(2, 5))
    dr.line(list(zip(x, y)), fill=255, width=width, joint="curve")
    if rng.random() < 0.6:   # underline flourish
        xs = np.linspace(20 + W * rng.uniform(0, 0.3), 20 + W * rng.uniform(0.7, 1.0), 50)
        ys = 20 + H * rng.uniform(0.85, 1.0) + 4 * np.sin(np.linspace(0, np.pi, 50))
        dr.line(list(zip(xs, ys)), fill=255, width=max(1, width - 1), joint="curve")
    a = np.asarray(im.rotate(rng.uniform(-12, 12), resample=Image.BILINEAR, expand=True), np.float32) / 255
    return np.clip(cv2.GaussianBlur(a, (0, 0), 0.6) * rng.uniform(0.75, 1.0), 0, 1)


def make_stain(rng: np.random.Generator, px_mm: float) -> np.ndarray:
    """A coffee or water stain: a blob with a darker tide line."""
    D = int(rng.uniform(20, 80) * px_mm)
    z = cv2.GaussianBlur(rng.normal(0, 1, (D, D)).astype(np.float32), (0, 0), D / 10)
    yy, xx = np.mgrid[0:D, 0:D]
    r = np.hypot(yy - D / 2, xx - D / 2) / (D / 2)
    blob = ((1 - r) * (1 + 0.6 * z / (z.std() + 1e-6))) > 0.35   # irregular, but inside its square
    blob = blob.astype(np.float32)
    ring = np.clip(blob - cv2.erode(blob, np.ones((7, 7), np.uint8)), 0, 1)
    a = cv2.GaussianBlur(blob * rng.uniform(0.08, 0.25) + ring * rng.uniform(0.2, 0.4), (0, 0), 2.0)
    return a


def overlay(img: np.ndarray, cover: np.ndarray, colour, x: int, y: int) -> np.ndarray:
    """Multiply ink of `colour` with coverage `cover` onto img (float RGB) at (x, y);
    returns the coverage placed in page coordinates."""
    h, w = img.shape[:2]
    ch, cw = cover.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + cw), min(h, y + ch)
    full = np.zeros((h, w), np.float32)
    if x1 <= x0 or y1 <= y0:
        return full
    c = cover[y0 - y:y1 - y, x0 - x:x1 - x]
    col = np.array(colour, np.float32) / 255
    img[y0:y1, x0:x1] *= 1 - c[..., None] * (1 - col[None, None, :])
    full[y0:y1, x0:x1] = c
    return full


def photocopy(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A photocopy of a rendered page: grey, contrast pushed, slightly scaled and
    rotated, toner specks, a soft blur."""
    h, w = img.shape[:2]
    g = img.mean(axis=2).astype(np.float32)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-0.8, 0.8), rng.uniform(0.98, 1.02))
    m[:, 2] += rng.uniform(-25, 25, 2)
    g = cv2.warpAffine(g, m, (w, h), borderValue=255)
    g = np.clip((g - 128) * rng.uniform(1.2, 1.6) + 128 + rng.uniform(-8, 8), 0, 255)
    g = g * rng.uniform(0.9, 0.97) + rng.uniform(0, 8)
    speck = rng.random((h, w)) < rng.uniform(2e-4, 1.5e-3)
    g[cv2.dilate(speck.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] *= 0.3
    g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.5, 1.0))
    return np.repeat(np.clip(g, 0, 255)[..., None], 3, axis=2).astype(np.uint8)


def wrinkle(rgb: np.ndarray, a: np.ndarray, strength: float, rng: np.random.Generator):
    """Compaction wrinkles: a smooth displacement field and shading streaks."""
    h, w = a.shape
    dx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 25)
    dy = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 25)
    dx *= strength * 2.5 / (dx.std() + 1e-6)
    dy *= strength * 2.5 / (dy.std() + 1e-6)
    mx = (np.arange(w, dtype=np.float32)[None, :] + dx).astype(np.float32)
    my = (np.arange(h, dtype=np.float32)[:, None] + dy).astype(np.float32)
    rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    a = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    n = rng.normal(0, 1, (h, w)).astype(np.float32)
    streak = cv2.GaussianBlur(n, (0, 0), sigmaX=3, sigmaY=12) - cv2.GaussianBlur(n, (0, 0), 30)
    rgb *= (1 + strength * 0.06 * streak / (streak.std() + 1e-6))[..., None]
    return rgb, a


def creases(rgb: np.ndarray, rng: np.random.Generator, n: int) -> list[int]:
    """Crease lines across the strip: a dark valley next to a light ridge."""
    h, w = rgb.shape[:2]
    rows = sorted(int(r) for r in rng.uniform(0.05 * h, 0.95 * h, n))
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    for r in rows:
        line = r + (xx - w / 2) * np.tan(np.radians(rng.uniform(-25, 25)))
        d = yy - line
        s = rng.uniform(0.8, 2.0)
        prof = 1 - rng.uniform(0.06, 0.15) * np.exp(-0.5 * (d / s) ** 2) + 0.04 * np.exp(-0.5 * ((d - 2.5 * s) / s) ** 2)
        rgb *= prof[..., None]
    return rows


def fold(rgb: np.ndarray, a: np.ndarray, rng: np.random.Generator, px_mm: float):
    """Fold-over: an end flap folded back over the strip (its blank back shows), or a
    flat pleat that hides a span in the middle. Returns rgb, a, info."""
    h, w = a.shape
    paper_white = np.percentile(rgb[a > 0.9].reshape(-1, 3), 90, axis=0) if (a > 0.9).any() else np.full(3, 250.0)
    L = int(rng.uniform(5, 40) * px_mm)
    if rng.random() < 0.65 and h > 3 * L:
        end = int(rng.integers(2))
        if end == 1:
            rgb, a = rgb[::-1], a[::-1]
        flap_a = a[:L][::-1].copy()
        rgb, a = rgb[L:].copy(), a[L:].copy()
        shade = (0.93 + 0.05 * np.linspace(0, 1, L, dtype=np.float32))[:, None, None]
        flap = paper_white[None, None, :] * shade * np.ones((L, w, 1), np.float32)
        fa = flap_a[..., None]
        rgb[:L] = rgb[:L] * (1 - fa) + flap * fa
        a[:L] = np.maximum(a[:L], flap_a)
        rgb[:3] *= 0.85
        if end == 1:
            rgb, a = rgb[::-1], a[::-1]
        return np.ascontiguousarray(rgb), np.ascontiguousarray(a), {
            "kind": "end_fold", "end": "start" if end == 0 else "finish", "occluded_px": L,
            "occluded_frac": round(2 * L / h, 4)}
    m = int(rng.uniform(0.2, 0.8) * h)
    L = min(L, (h - m) // 3)
    rgb = np.concatenate([rgb[:m], rgb[m + 2 * L:]])
    a = np.concatenate([a[:m], a[m + 2 * L:]])
    rgb[max(0, m - 2):m + 2] *= 0.8
    return rgb, a, {"kind": "pleat", "at_px": m, "occluded_px": 2 * L, "occluded_frac": round(2 * L / h, 4)}


def tear(rgb: np.ndarray, a: np.ndarray, rng: np.random.Generator, px_mm: float, n_seg: int):
    """Tear a strip across into n_seg pieces along ragged, slanted lines. Returns a list of
    (rgb, a, row0, row1) with rows in the strip's own length coordinate."""
    h, w = a.shape
    min_len = int(25 * px_mm)
    if h < n_seg * min_len:
        return [(rgb, a, 0, h)]
    cuts = np.sort(rng.uniform(min_len, h - min_len, n_seg - 1))
    if np.any(np.diff(np.r_[0, cuts, h]) < min_len):
        cuts = np.linspace(0, h, n_seg + 1)[1:-1]
    xs = np.arange(w)
    bounds = [np.full(w, -1e9)]
    for c in cuts:
        slope = np.tan(np.radians(rng.uniform(-50, 50)))
        bounds.append(c + slope * (xs - w / 2) + 3 * ou(w, 6, rng))
    bounds.append(np.full(w, 1e9))
    rows = np.arange(h, dtype=np.float32)[:, None]
    out = []
    for i in range(n_seg):
        m = np.clip(rows - bounds[i][None, :], 0, 1) * np.clip(bounds[i + 1][None, :] - rows, 0, 1)
        r0 = int(max(0, np.floor(bounds[i].min())))
        r1 = int(min(h, np.ceil(bounds[i + 1].max())))
        seg_a = (a * m)[r0:r1]
        if (seg_a > 0.5).sum() < 10 * px_mm * w * 0.3:
            continue
        out.append((rgb[r0:r1].copy(), np.ascontiguousarray(seg_a), r0, r1))
    return out or [(rgb, a, 0, h)]


def junk_piece(img: np.ndarray, rng: np.random.Generator, p: Params) -> tuple[np.ndarray, np.ndarray, str]:
    """A distractor: cross-cut confetti from this page, a kraft-envelope strip, or a
    strip of coloured paper (vertical frame, rgb + coverage)."""
    px_mm = p.dpi / MM_PER_INCH
    kind = str(rng.choice(["confetti", "kraft", "coloured"], p=[0.5, 0.3, 0.2]))
    if kind == "confetti":
        wd, ln = rng.uniform(3, 5) * px_mm, rng.uniform(15, 50) * px_mm
        h, w = img.shape[:2]
        x = rng.uniform(0, w - wd - 20)
        y0 = int(rng.uniform(0, h - ln))
        sub = img[y0:y0 + int(ln)]
        rgb, a, _, _ = strip_rgba(sub, np.full(len(sub), x), np.full(len(sub), x + wd), p, rng)
    else:
        wd, ln = rng.uniform(3, 8) * px_mm, rng.uniform(50, 250) * px_mm
        base = np.array((178, 140, 95) if kind == "kraft" else
                        [(250, 240, 150), (245, 200, 210), (200, 235, 200)][rng.integers(3)], np.float32)
        H, W = int(ln), int(wd + 20)
        sheet = np.ones((H, W, 3), np.float32) * base
        sheet += cv2.GaussianBlur(rng.normal(0, 6, (H, W)).astype(np.float32), (0, 0), 2)[..., None]
        if kind == "kraft" and rng.random() < 0.5:
            for r in rng.uniform(0, H, 4):
                sheet[int(r):int(r) + 3] *= 0.5
        rgb, a, _, _ = strip_rgba(sheet, np.full(H, 10.0), np.full(H, 10.0 + wd), p, rng)
    if (a > 0.5).sum() < 200:          # degenerate cut-out: fall back to a plain paper strip
        return junk_piece(img, rng, replace(p, junk_frac=0.0)) if kind == "confetti" and rng.random() < 0.9 \
            else (np.full((400, 60, 3), 240, np.float32), np.pad(np.ones((400, 40), np.float32), ((0, 0), (10, 10))), "coloured")
    rgb, a, _ = bend(rgb, a, p, rng)
    return rgb, a, kind


def spread(p: Params, rng: np.random.Generator) -> Params:
    """Per-page draw of the physical knobs within x/÷(1 + param_spread)."""
    if p.param_spread <= 0:
        return p
    s = np.log1p(p.param_spread)
    q = replace(p)
    for k in SPREAD_KEYS:
        setattr(q, k, getattr(p, k) * float(np.exp(rng.uniform(-s, s))))
    q.blur_max = max(q.blur_max, q.blur_min + 0.05)
    return q


# shredder profiles (model1_reassembly/docs/robustness_plan.md): one shredder and scanner shared by
# the pages of a case; param_spread then varies each page a little around it
PROFILE_R = 2.0          # every SPREAD_KEYS knob within x/÷ PROFILE_R of the base value
PROFILE_SPREAD = 0.1     # within-case spread


def draw_profile(rng: np.random.Generator, r: float = PROFILE_R, corner: str | None = None) -> dict[str, float]:
    """A profile as one factor per knob in SPREAD_KEYS, log-uniform in [1/r, r];
    corner "low" / "high" puts every knob at 1/r or r."""
    if corner is not None:
        return {k: float(r if corner == "high" else 1 / r) for k in SPREAD_KEYS}
    s = np.log(r)
    return {k: float(np.exp(rng.uniform(-s, s))) for k in SPREAD_KEYS}


def apply_profile(base: Params, factors: dict[str, float], spread: float = PROFILE_SPREAD) -> Params:
    """The base settings with a profile's factors applied and the within-case spread set."""
    q = replace(base, param_spread=spread)
    for k, f in factors.items():
        setattr(q, k, getattr(base, k) * f)
    q.ink_loss = min(q.ink_loss, 0.95)
    q.blur_max = max(q.blur_max, q.blur_min + 0.05)
    return q


# ----------------------------------------------------------------------------- dataset

@dataclass
class StripRec:
    """A cut, bent strip waiting for a flatbed layout (images on disk)."""
    pid: str
    page_id: str
    k: int
    path: str               # BGRA png, vertical frame
    back_path: str | None
    flip: bool


def iter_pages(pdfs: list[Path], p: Params):
    for pdf in pdfs:
        with pymupdf.open(pdf) as doc:
            n = len(doc) if p.max_pages_per_doc is None else min(len(doc), p.max_pages_per_doc)
            for i in range(n):
                yield pdf, pdf.stem, i


def sheets(pdfs: list[Path], p: Params):
    """Duplex sheets: consecutive pages of one document go front and back. A document
    split into one-page PDFs (<doc>_p<N>.pdf) counts as one document. Yields
    ((pdf, doc_id, page index), (back pdf, back page index) or None)."""
    import re
    pages = list(iter_pages(pdfs, p))
    key = lambda e: re.sub(r"_p\d+$", "", e[1])
    k = 0
    while k < len(pages):
        if k + 1 < len(pages) and key(pages[k + 1]) == key(pages[k]):
            yield pages[k], (pages[k + 1][0], pages[k + 1][2])
            k += 2
        else:
            yield pages[k], None
            k += 1


def page_rng(p: Params, page_no: int) -> np.random.Generator:
    return np.random.default_rng([p.seed, page_no])


def new_id(rng: np.random.Generator) -> str:
    return f"{int(rng.integers(0, 2 ** 48)):012x}"


def emit(rgb, a, back, pid, page_id, k, flip, p, rng, out, res) -> float:
    """Scan one piece now (single-piece scans) or park it for the flatbed. Returns skew."""
    if p.per_scan <= 1 and not p.backs:
        piece, skew = scan_piece(rgb, a, p, rng)
        if flip:
            piece = cv2.rotate(piece, cv2.ROTATE_180)
        cv2.imwrite(str(out / "pieces" / f"{pid}.jpg"), piece, [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_quality])
        if p.duplex:
            # the strip turned over its long axis: the back reads normally with the cut edges
            # swapped, so its order runs the other way; a strip upside down stays upside down
            if back is None:
                back = np.zeros_like(rgb) + np.percentile(rgb.reshape(-1, 3), 90, axis=0)
            bpiece, _ = scan_piece(np.ascontiguousarray(np.fliplr(back)), np.ascontiguousarray(np.fliplr(a)), p, rng)
            if flip:
                bpiece = cv2.rotate(bpiece, cv2.ROTATE_180)
            cv2.imwrite(str(out / "pieces_back" / f"{pid}.jpg"), bpiece, [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_quality])
        return skew
    sdir = out / "_strips"
    bgra = np.dstack([np.clip(rgb[..., ::-1], 0, 255), np.clip(a * 255, 0, 255)]).astype(np.uint8)
    path = sdir / f"{pid}.png"
    cv2.imwrite(str(path), bgra)
    bpath = None
    if back is not None:
        bpath = sdir / f"{pid}_b.png"
        cv2.imwrite(str(bpath), np.clip(back[..., ::-1], 0, 255).astype(np.uint8))
    res["pending"].append(StripRec(pid, page_id, k, str(path), None if bpath is None else str(bpath), flip))
    return 0.0


def shred_page(job: tuple) -> dict | None:
    """Cut and scan one page (and its photocopy twin, if any)."""
    pdf, doc_id, pi, page_no, out, p0 = job[:6]
    back_src = job[6] if len(job) > 6 else None          # (pdf, page index) printed on the back
    rng = page_rng(p0, page_no)
    p = spread(p0, rng)
    px_mm = p.dpi / MM_PER_INCH
    doc_rng = np.random.default_rng([p.seed, zlib.crc32(doc_id.encode()), 7])
    stocks = np.clip(np.array([0.995, 0.985, 0.96]) + np.random.default_rng(p.seed).normal(
        0, 0.012, (max(1, p.paper_stocks), 3)), 0.9, 1.0)
    stocks = 1 - p.paper_tint * (1 - stocks)
    tint_doc = stocks[doc_rng.integers(len(stocks))]
    pitch_mm = p.strip_mm
    if p.mixed_widths and doc_rng.random() < p.mixed_prob:      # this document went through another shredder
        pitch_mm = float(doc_rng.choice([float(v) for v in p.mixed_widths.split(",")]))
    relaid = False
    with pymupdf.open(pdf) as doc:
        page = doc[pi]
        text = page.get_text()
        if rng.random() < p.relayout_prob:
            rdoc = relayout(page, rng)
            base = render(rdoc[0], p.dpi)
            text = rdoc[0].get_text()
            relaid = True
        else:
            base = render(page, p.dpi)
    if (base.mean(axis=2) < INK_LEVEL).mean() < 1e-4:
        return None
    page_id = f"{doc_id}/p{pi}"
    back_page, back_info = None, None
    if p.duplex:
        back_page = np.full_like(base, 255)
        back_info = {"page_id": None, "text": ""}
        if back_src is not None:
            bpdf, bpi = back_src
            with pymupdf.open(bpdf) as bdoc:
                b = render(bdoc[bpi], p.dpi)
                back_info = {"page_id": f"{bpdf.stem}/p{bpi}", "text": bdoc[bpi].get_text()}
            hh, ww = min(b.shape[0], base.shape[0]), min(b.shape[1], base.shape[1])
            back_page[:hh, :ww] = b[:hh, :ww]
    variants = [(page_id, base, {})]
    if rng.random() < p.duplicate_prob:
        variants.append((page_id + "#copy", photocopy(base, rng), {"duplicate_of": page_id}))
    res = {"page_no": page_no, "relaid": relaid, "pages": {}, "pieces": {}, "cuts": {}, "missing": [],
           "pending": [], "damage": {}, "damage_pages": {}, "segments": {}, "junk_pages": {}, "backs": {}}
    for vid, img0, vinfo in variants:
        shred_variant(vid, doc_id, img0, text, vinfo, tint_doc, pitch_mm, page_no, p, rng, out, res, back_page)
        if back_info is not None:
            res["backs"][vid] = back_info
    return res


def shred_variant(page_id, doc_id, img0, text, vinfo, tint_doc, pitch_mm, page_no, p, rng, out, res,
                  back_page=None) -> None:
    px_mm = p.dpi / MM_PER_INCH
    pdmg = dict(vinfo)
    img = img0
    if rng.random() < p.sideways_prob:                # fed sideways: cuts run along the lines
        img = np.ascontiguousarray(np.rot90(img, 1 if rng.random() < 0.5 else 3))
        pdmg["sideways"] = True
    gray_ink = img.mean(axis=2) < INK_LEVEL
    tint = np.clip(tint_doc + rng.normal(0, 0.002, 3), 0.9, 1.0)
    img = paper(img, tint, rng).astype(np.float32)
    h, w = img.shape[:2]
    overlays = {}
    if rng.random() < p.stain_prob:
        st = np.zeros((h, w), np.float32)
        for _ in range(int(rng.integers(1, 3))):
            s = make_stain(rng, px_mm)
            st += overlay(img, s, (150, 105, 55), int(rng.uniform(-s.shape[1] / 2, w - s.shape[1] / 2)),
                          int(rng.uniform(-s.shape[0] / 2, h - s.shape[0] / 2)))
        overlays["stain"] = st
    if rng.random() < p.signature_prob:
        sg = make_signature(rng, px_mm)
        ink = INKS["pen_blue"] if rng.random() < 0.8 else INKS["black"]
        overlays["signature"] = overlay(img, sg, ink, int(rng.uniform(0.4, 0.75) * w - sg.shape[1] / 2),
                                        int(rng.uniform(0.7, 0.9) * h - sg.shape[0] / 2))
    if rng.random() < p.stamp_prob:
        stp = make_stamp(rng, px_mm)
        ink = INKS["blue"] if rng.random() < 0.6 else INKS["violet"]
        overlays["stamp"] = overlay(img, stp, ink, int(rng.uniform(0.2, 0.65) * w - stp.shape[1] / 2),
                                    int(rng.uniform(0.65, 0.9) * h - stp.shape[0] / 2))
    for k in overlays:
        pdmg[k] = True
    if pitch_mm != p.strip_mm:
        pdmg["strip_mm"] = pitch_mm
    back, back_ink = None, None
    if back_page is not None and not pdmg.get("sideways"):
        back = paper(np.fliplr(back_page).astype(np.float32), tint, rng).astype(np.float32)  # front coordinates
        back_ink = np.fliplr(back_page.mean(axis=2) < INK_LEVEL)
        if p.show_through > 0:
            img *= (1 - p.show_through * (1 - np.fliplr(back_page).astype(np.float32) / 255))
    elif p.backs:
        from .datasets import physical_scans as ps
        back_page = ps.render_back(page_no + 1, w, h, p.dpi)
        back = paper(np.fliplr(back_page).astype(np.float32), tint, rng).astype(np.float32)  # front coordinates
        if p.show_through > 0:
            img *= (1 - p.show_through * (1 - np.fliplr(back_page).astype(np.float32) / 255))

    q = replace(p, strip_mm=pitch_mm)
    cuts = page_cuts(w, h, gray_ink, q, rng)
    n_strips = len(cuts) + 1
    lines = [None] + [c.line for c in cuts] + [None]
    kinds = ["page_edge"] + [c.kind for c in cuts] + ["page_edge"]
    inks = [None] + [c.ink for c in cuts] + [None]
    pt = PageTruth(page_id, doc_id, text, w, h, [])           # height_px: across the strips
    res["pages"][page_id] = pt
    if pdmg:
        res["damage_pages"][page_id] = pdmg
    for k in range(n_strips):
        left, right = lines[k], lines[k + 1]
        rgb, a, x0, brgb = strip_rgba(img, left, right, p, rng, back)
        if (a > 0.5).sum(axis=1).mean() < 0.8 * px_mm:          # sliver under 0.8 mm
            pt.strip_ids.append(None)
            res["missing"].append({"page_id": page_id, "doc_id": doc_id, "strip_index": k,
                                   "reason": "sliver under 0.8 mm"})
            continue
        inside = a > 0.5
        region = gray_ink[:, x0:x0 + a.shape[1]]
        ink = float(region[inside].mean()) if inside.any() else 0.0
        bink = None if back_ink is None else (
            float(back_ink[:, x0:x0 + a.shape[1]][inside].mean()) if inside.any() else 0.0)
        width = float(inside.sum(axis=1).mean())
        dmg = {k2: v for k2, v in pdmg.items() if k2 in ("sideways", "duplicate_of", "strip_mm")}
        for name, cov in overlays.items():
            frac = float((cov[:, x0:x0 + a.shape[1]][inside] > 0.1).mean())
            if frac > 0:
                dmg[name] = round(frac, 4)
        rgb, a, brgb = bend(rgb, a, p, rng, brgb)
        if rng.random() < p.wrinkle_prob:
            s = float(rng.uniform(0.3, 1.0))
            rgb, a = wrinkle(rgb, a, s, rng)
            dmg["wrinkle"] = round(s, 3)
        if rng.random() < p.fold_prob and brgb is None:
            rgb, a, info = fold(rgb, a, rng, px_mm)
            dmg["fold"] = info
        if rng.random() < p.crease_prob:
            dmg["creases"] = creases(rgb, rng, int(rng.integers(1, 4)))
        yt = float(left.mean()) if left is not None else 0.0
        yb = float(right.mean()) if right is not None else float(w)
        if p.drop_blank and ink == 0.0 and not bink:     # duplex: blank on both sides
            pt.strip_ids.append(None)
            res["missing"].append({"page_id": page_id, "doc_id": doc_id, "strip_index": k,
                                   "reason": "blank strip dropped (--drop-blank)"})
            continue
        segs = [(rgb, a, 0, a.shape[0])]
        if rng.random() < p.tear_prob and brgb is None:
            segs = tear(rgb, a, rng, px_mm, int(rng.integers(2, 5)))
        anchor = max(range(len(segs)), key=lambda i: segs[i][3] - segs[i][2])
        seg_recs = []
        for si, (srgb, sa, r0, r1) in enumerate(segs):
            pid = new_id(rng)
            flip = bool(rng.random() < p.flip_prob)
            sd = dict(dmg)
            if len(segs) > 1:
                sd["torn"] = {"segment": si, "n_segments": len(segs), "y0_px": r0, "y1_px": r1,
                              "strip_index": k, "anchor": si == anchor}
            if si == anchor:
                truth = PieceTruth(pid, doc_id, page_id, k, n_strips, flip, 0.0, yt, yb, kinds[k], kinds[k + 1], ink)
                pt.strip_ids.append(pid)
            else:   # extra fragments: a one-piece pseudo page each, so the contract still holds
                fid = f"{page_id}#frag{k}.{si}"
                truth = PieceTruth(pid, doc_id, fid, 0, 1, flip, 0.0, yt, yb, "page_edge", "page_edge", ink)
                res["pages"][fid] = PageTruth(fid, doc_id, "", w, r1 - r0, [pid])
            truth.skew_deg = emit(srgb, sa, brgb, pid, truth.page_id, truth.strip_index, flip, p, rng, out, res)
            res["pieces"][pid] = truth
            res["cuts"][pid] = {"top_ink": inks[k], "bottom_ink": inks[k + 1], "width_px": width,
                                "strip_mm": pitch_mm}
            if bink is not None:
                res["cuts"][pid]["back_ink"] = bink
            if sd:
                res["damage"][pid] = sd
            seg_recs.append({"piece_id": pid, "segment": si, "y0_px": r0, "y1_px": r1})
        if len(segs) > 1:
            res["segments"][seg_recs[anchor]["piece_id"]] = {"page_id": page_id, "strip_index": k,
                                                               "fragments": seg_recs}
    # distractors from the same bag
    for _ in range(rng.poisson(p.junk_frac * n_strips) if p.junk_frac > 0 else 0):
        rgb, a, kind = junk_piece(img, rng, p)
        pid = new_id(rng)
        jpage = f"_junk/{pid}"
        flip = bool(rng.random() < 0.5)
        truth = PieceTruth(pid, "_junk", jpage, 0, 1, flip, 0.0, 0.0, 0.0, "page_edge", "page_edge", 0.0)
        truth.skew_deg = emit(rgb, a, None, pid, jpage, 0, flip, p, rng, out, res)
        res["pieces"][pid] = truth
        res["pages"][jpage] = PageTruth(jpage, "_junk", "", 0, 0, [pid])
        res["damage"][pid] = {"junk": kind}


def choose_drops(gt_pages: dict, pieces: dict, p: Params, rng: np.random.Generator) -> list[str]:
    """Missing strips: drop_frac of the real strips, a share of them in runs of 2-5
    neighbours (strips of one page stay together in a bin and get lost together)."""
    present = sorted(pid for pid, t in pieces.items() if t.doc_id != "_junk" and "#frag" not in t.page_id)
    target = int(round(p.drop_frac * len(present)))
    drop: set[str] = set()
    pages = [pg for pg in gt_pages.values() if "#frag" not in pg.page_id and not pg.page_id.startswith("_junk")]
    tries = 0
    while len(drop) < target * p.drop_run_frac and pages and tries < 10 * target:
        tries += 1
        pg = pages[rng.integers(len(pages))]
        ids = [s for s in pg.strip_ids if s is not None]
        if len(ids) < 6:
            continue
        run = int(rng.integers(2, 6))
        st = int(rng.integers(0, len(ids) - run))
        drop.update(ids[st:st + run])
    rest = [x for x in present if x not in drop]
    need = max(0, target - len(drop))
    drop.update(rng.choice(rest, size=min(need, len(rest)), replace=False).tolist() if need else [])
    return sorted(drop)


def shred(pdfs: list[Path], out: Path, p: Params, workers: int = 1, damage: str = "none") -> GroundTruth:
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    if p.per_scan > 1 or p.backs:
        (out / "_strips").mkdir(parents=True, exist_ok=True)
    if p.duplex:
        if p.per_scan > 1 or p.backs:
            raise ValueError("duplex scans one strip at a time, without position codes")
        (out / "pieces_back").mkdir(parents=True, exist_ok=True)
        jobs = [(pdf, doc_id, pi, n, out, p, back) for n, ((pdf, doc_id, pi), back) in enumerate(sheets(pdfs, p))]
    else:
        jobs = [(pdf, doc_id, pi, n, out, p) for n, (pdf, doc_id, pi) in enumerate(iter_pages(pdfs, p))]
    pieces: dict[str, PieceTruth] = {}
    pages: dict[str, PageTruth] = {}
    cuts_info: dict[str, dict] = {}
    dmg: dict[str, dict] = {}
    dmg_pages: dict[str, dict] = {}
    segments: dict[str, dict] = {}
    backs: dict[str, dict] = {}
    missing: list[dict] = []
    pending: list[StripRec] = []
    relaid, page_ids = [], {}
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(shred_page, jobs, chunksize=1))
    else:
        results = [shred_page(j) for j in jobs]
    for r in results:
        if r is None:
            continue
        pages.update(r["pages"])
        pieces.update(r["pieces"])
        cuts_info.update(r["cuts"])
        dmg.update(r["damage"])
        dmg_pages.update(r["damage_pages"])
        segments.update(r["segments"])
        backs.update(r["backs"])
        missing += r["missing"]
        pending += r["pending"]
        page_ids[r["page_no"]] = [k for k in r["pages"] if "#" not in k and not k.startswith("_junk")]
        if r["relaid"]:
            relaid += page_ids[r["page_no"]]
    rng = np.random.default_rng([p.seed, 999_999])

    def remove(pid: str, reason: str) -> None:
        t = pieces.pop(pid)
        cuts_info.pop(pid, None)
        (out / "pieces" / f"{pid}.jpg").unlink(missing_ok=True)
        (out / "pieces_back" / f"{pid}.jpg").unlink(missing_ok=True)
        pg = pages[t.page_id]
        if pid in pg.strip_ids:
            pg.strip_ids[pg.strip_ids.index(pid)] = None
        d = asdict(t); d["reason"] = reason
        missing.append(d)

    if pending:
        from .datasets import physical_scans as ps
        for pid, reason in ps.lay_out_and_scan(pending, pieces, out, p, rng, dmg).items():
            remove(pid, reason)
        if p.backs:   # what the print shop would have produced with physical_scans backs
            px_mm = p.dpi / MM_PER_INCH
            reg = {"pages": {}}
            for r in results:
                if r is None:
                    continue
                pg = r["pages"][page_ids[r["page_no"]][0]]
                reg["pages"][str(r["page_no"] + 1)] = {"page_id": pg.page_id, "doc_id": pg.doc_id, "text": pg.text,
                                                       "w_mm": pg.height_px / px_mm, "h_mm": pg.width_px / px_mm}
            (out / "flatbed" / "registry.json").write_text(json.dumps(reg, ensure_ascii=False))
        else:
            import shutil
            shutil.rmtree(out / "_strips", ignore_errors=True)

    if p.drop_frac > 0:
        for pid in choose_drops(pages, pieces, p, rng):
            if pid in pieces:
                remove(pid, "dropped (lost)")
    # pseudo pages whose only fragment was removed
    for k in [k for k, pg in pages.items() if ("#frag" in k or k.startswith("_junk")) and not any(pg.strip_ids)]:
        pages.pop(k)
    for pid in list(dmg):
        if pid not in pieces:
            dmg[pid]["missing"] = True

    gt = GroundTruth(CONTRACT_VERSION, pieces, pages, missing)
    gt.save(out / "ground_truth.json")
    data = json.loads((out / "ground_truth.json").read_text())
    data["damage_preset"] = damage
    data["damage"] = dmg
    data["damage_pages"] = dmg_pages
    data["segments"] = segments
    if p.duplex:
        data["backs"] = backs       # front page id -> the page printed on its back ({page_id, text})
    (out / "ground_truth.json").write_text(json.dumps(data, indent=1))
    manifest = {
        "version": CONTRACT_VERSION,
        "scenario": {"mode": "strip_shredder", "dpi": p.dpi, "flips_possible": p.flip_prob > 0,
                     "pieces_may_be_missing": bool(missing), "cut_direction": "vertical",
                     "strip_mm": p.strip_mm, "damage": damage, "duplex": p.duplex},
        "pieces": [{"id": pid, "file": f"pieces/{pid}.jpg", **({"back_file": f"pieces_back/{pid}.jpg"}
                                                               if p.duplex else {})} for pid in sorted(pieces)],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "generator_params.json").write_text(json.dumps(
        {**asdict(p), "generator": "strip.shredder", "damage": damage, "relaid_out_pages": relaid,
         "pdfs": [str(x) for x in pdfs]}, indent=1))
    (out / "cuts.json").write_text(json.dumps(cuts_info))
    return gt


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strip-shred PDF pages and scan the strips")
    ap.add_argument("pdfs", type=Path, help="a PDF or a directory of PDFs")
    ap.add_argument("out", type=Path)
    ap.add_argument("--preset", choices=sorted(PRESETS), help="strip width preset (sets --strip-mm)")
    ap.add_argument("--damage", choices=sorted(DAMAGE_PRESETS), default="none",
                    help="real-world damage mix; explicit flags given on the command line win")
    ap.add_argument("--workers", type=int, default=1, help="pages processed in parallel")
    for f in fields(Params):
        default = f.default
        flag = "--" + f.name.replace("_", "-")
        if isinstance(default, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        elif default is None:
            ap.add_argument(flag, type=int, default=None)
        else:
            ap.add_argument(flag, type=type(default), default=None)
    return ap


def params_from_args(args) -> Params:
    """Defaults < damage preset < width preset < explicit flags."""
    p = Params(**DAMAGE_PRESETS[args.damage])
    if args.preset:
        p.strip_mm = PRESETS[args.preset]
    for f in fields(Params):
        v = getattr(args, f.name)
        if v is not None:
            setattr(p, f.name, v)
    return p


def main() -> None:
    args = build_parser().parse_args()
    pdfs = sorted(args.pdfs.glob("*.pdf")) if args.pdfs.is_dir() else [args.pdfs]
    p = params_from_args(args)
    gt = shred(pdfs, args.out, p, args.workers, args.damage)
    kinds: dict[str, int] = {}
    for t in gt.pieces.values():
        kinds[t.bottom_edge] = kinds.get(t.bottom_edge, 0) + 1
    print(f"{len(pdfs)} PDFs, {len(gt.pages)} pages -> {len(gt.pieces)} pieces "
          f"({len(gt.missing)} missing) in {args.out}")
    print("cut edges:", {k: v for k, v in sorted(kinds.items()) if k != "page_edge"})


if __name__ == "__main__":
    main()

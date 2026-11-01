"""Physical blind test: back-side position codes, flatbed segmentation, and ground truth
built from scans of real shredded paper. Protocol: model1_reassembly/docs/physical_protocol_shredder.md.

Ground truth that the solver cannot see. Every page is printed duplex: the front is
the document, the back carries a machine-readable position code in light grey bars:

  - x code: one band per bit of a reflected Gray code over 0.5 mm cells across the
    page width. Every strip carries the code of the cells it was cut from, so its
    back gives its exact x range on the page (order and missing neighbours).
  - page code: 12-bit page number + 4-bit CRC, bars across the full width, so every
    strip carries it.
  - a black reference band, a white reference gap and an end mark, which fix the
    reading direction (which end of the strip is the page top) and the threshold.
  The block is printed twice down the page; the two copies must agree.

Fronts and backs are scanned as a sandwich (strips between two clear sheets, the
blue card on top), turned over between the two scans, so sheet i of the backs holds
the same strips as sheet i of the fronts. Each back piece is linked to its front
piece by the shape of its torn edges (unique, like a fingerprint), checked against
the mirrored position on the glass. The solver only ever receives the fronts.

    # 1. print: the documents with the code on the back (duplex, flip on long edge)
    python -m strip.datasets.physical_scans backs <pdf or dir> <print_dir>
    # 2. shred, mix, scan fronts as print_dir/../scans/front_0001.png ..., then the
    #    same sheets turned over as back_0001.png ...
    # 3. build the dataset (pieces from the fronts, ground truth from the backs)
    python -m strip.datasets.physical_scans build <scans_dir> <print_dir>/registry.json <out_dataset>
    # simulated end-to-end check (strip.shredder --per-scan 8 --backs true)
    python -m strip.datasets.physical_scans selftest <simulated_dataset>
    # does the back code show through on the fronts?
    python -m strip.datasets.physical_scans leaktest <dataset> <registry.json>
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from scipy.optimize import linear_sum_assignment

from ..contract import CONTRACT_VERSION, GroundTruth, PageTruth, PieceTruth

MM_PER_INCH = 25.4
BACKING_RGB = (38, 72, 150)      # same card as generate.BACKING_RGB (kept local: no circular import)
PAD = 30

# ----------------------------------------------------------------------------- code layout
CELL_MM = 0.5
X_BITS = 9                       # 512 cells x 0.5 mm = 256 mm
PAGE_BITS = 12                   # pages 1..4095
CRC_BITS = 4
REF_MM, WHITE_MM, BAND_MM, GAP_MM, END_MM = 4.0, 3.0, 3.0, 1.0, 2.0
COPY_Y_MM = (15.0, 150.0)        # code block starts, mm from the page top (back side)
BAR_GREY = 0.62                  # bar reflectance (1 = paper): light, to limit show-through


def crc4(v: int, bits: int = PAGE_BITS) -> int:
    """CRC-4/ITU (poly x^4 + x + 1) of a `bits`-bit value."""
    reg = 0
    for i in range(bits - 1, -1, -1):
        fb = ((reg >> 3) & 1) ^ ((v >> i) & 1)
        reg = ((reg << 1) & 0xF) ^ (0x3 if fb else 0)
    return reg


def gray(i: int) -> int:
    return i ^ (i >> 1)


def ungray(g: np.ndarray) -> np.ndarray:
    g = np.asarray(g, np.int64)
    out = g.copy()
    s = g >> 1
    while s.any():
        out ^= s
        s >>= 1
    return out


def bands() -> list[tuple[str, float, float]]:
    """(name, y0, y1) in mm within one code block."""
    out, y = [("ref", 0.0, REF_MM)], REF_MM + WHITE_MM
    for b in range(X_BITS):
        out.append((f"x{b}", y, y + BAND_MM)); y += BAND_MM + GAP_MM
    for b in range(PAGE_BITS + CRC_BITS):
        out.append((f"p{b}", y, y + BAND_MM)); y += BAND_MM + GAP_MM
    out.append(("end", y, y + END_MM))
    return out


BLOCK_MM = bands()[-1][2]


def page_word(page_no: int) -> int:
    if not 1 <= page_no < 2 ** PAGE_BITS:
        raise ValueError(f"page number {page_no} out of range")
    return (page_no << CRC_BITS) | crc4(page_no)


def back_rects(page_no: int, w_mm: float, h_mm: float) -> list[tuple[float, float, float, float]]:
    """Bars of the back-side code, (x0, y0, x1, y1) in mm, back-page coordinates."""
    word = page_word(page_no)
    nbits = PAGE_BITS + CRC_BITS
    ncell = int(np.ceil(w_mm / CELL_MM))
    if ncell > 2 ** X_BITS:
        raise ValueError("page too wide for the x code")
    codes = [gray(i) for i in range(ncell)]
    rects = []
    for y0 in COPY_Y_MM:
        if y0 + BLOCK_MM > h_mm - 3:
            continue
        for name, a, b in bands():
            ya, yb = y0 + a, y0 + b
            if name in ("ref", "end"):
                rects.append((0.0, ya, w_mm, yb))
            elif name[0] == "p":
                if (word >> (nbits - 1 - int(name[1:]))) & 1:
                    rects.append((0.0, ya, w_mm, yb))
            else:
                bit = X_BITS - 1 - int(name[1:])          # x0 is the MSB
                start = None
                for i in range(ncell + 1):
                    on = i < ncell and (codes[i] >> bit) & 1
                    if on and start is None:
                        start = i
                    if not on and start is not None:
                        rects.append((start * CELL_MM, ya, min(i * CELL_MM, w_mm), yb)); start = None
    return rects


def render_back(page_no: int, w_px: int, h_px: int, dpi: int) -> np.ndarray:
    """The printed back side as an RGB image (back-page coordinates)."""
    px = dpi / MM_PER_INCH
    img = np.full((h_px, w_px, 3), 255, np.uint8)
    v = int(round(255 * BAR_GREY))
    for x0, y0, x1, y1 in back_rects(page_no, w_px / px, h_px / px):
        img[int(round(y0 * px)):int(round(y1 * px)), int(round(x0 * px)):int(round(x1 * px))] = v
    return img


def make_backs(pdfs: list[Path], out_dir: Path) -> dict:
    """duplex.pdf (front, back, front, back, ...) to print duplex flipping on the long edge,
    and registry.json mapping each page number to its source page."""
    out_dir.mkdir(parents=True, exist_ok=True)
    duplex = pymupdf.open()
    registry = {"code": {"cell_mm": CELL_MM, "x_bits": X_BITS, "page_bits": PAGE_BITS,
                         "copies_mm": COPY_Y_MM, "bar_grey": BAR_GREY,
                         "duplex": "long-edge flip: front x = page width - back x"},
                "pages": {}}
    n = 0
    for pdf in pdfs:
        with pymupdf.open(pdf) as doc:
            for i, page in enumerate(doc):
                n += 1
                r = page.rect
                duplex.insert_pdf(doc, from_page=i, to_page=i)
                back = duplex.new_page(width=r.width, height=r.height)
                s = 72 / MM_PER_INCH
                shape = back.new_shape()
                for x0, y0, x1, y1 in back_rects(n, r.width / s, r.height / s):
                    shape.draw_rect(pymupdf.Rect(x0 * s, y0 * s, x1 * s, y1 * s))
                shape.finish(color=None, fill=(BAR_GREY,) * 3, width=0)
                shape.commit()
                registry["pages"][str(n)] = {"pdf": str(pdf), "page": i, "doc_id": pdf.stem,
                                             "page_id": f"{pdf.stem}/p{i}",
                                             "w_mm": r.width / s, "h_mm": r.height / s,
                                             "text": page.get_text()}
    duplex.save(out_dir / "duplex.pdf")
    (out_dir / "registry.json").write_text(json.dumps(registry, indent=1, ensure_ascii=False))
    return registry


# ----------------------------------------------------------------------------- segmentation

def backing_mask(img_bgr: np.ndarray, thresh: float = 55.0) -> np.ndarray:
    """True where the pixel looks like the blue card. The backing colour is estimated
    from the scan border, so lighting changes are absorbed."""
    h, w = img_bgr.shape[:2]
    border = np.concatenate([img_bgr[:8].reshape(-1, 3), img_bgr[-8:].reshape(-1, 3),
                             img_bgr[:, :8].reshape(-1, 3), img_bgr[:, -8:].reshape(-1, 3)])
    ref = np.median(border, axis=0)
    d = np.linalg.norm(img_bgr.astype(np.float32) - ref[None, None, :], axis=2)
    return d < thresh


def segment_scan(img_bgr: np.ndarray, dpi: int = 300, min_len_mm: float = 30.0,
                 min_width_mm: float = 1.0) -> list[dict]:
    """Cut every strip out of a flatbed scan. Returns dicts with the contract piece
    (BGR, deskewed, long axis vertical, then rotated 90° clockwise), the strip mask in
    the deskewed vertical frame, the centroid in scan pixels, and the deskew angle."""
    px = dpi / MM_PER_INCH
    paper = ~backing_mask(img_bgr)
    paper = cv2.morphologyEx(paper.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(paper, connectivity=8)
    out = []
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA]
        if area < min_len_mm * min_width_mm * px * px:
            continue
        ys, xs = np.nonzero(lab == k)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        ctr = pts.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((pts - ctr).T))
        vx, vy = evecs[:, 1]
        if vy < 0:
            vx, vy = -vx, -vy
        theta = float(np.degrees(np.arctan2(vx, vy)))      # tilt of the long axis from vertical
        if abs(theta) > 60:
            continue                                        # strips are laid roughly vertical
        # pick the rotation sign that makes the strip narrowest
        best_w = None
        for ang_c in (theta, -theta):
            R = cv2.getRotationMatrix2D((0, 0), ang_c, 1.0)
            xr = pts @ R[:, :2].T
            wdt = np.ptp(xr[:, 0])
            if best_w is None or wdt < best_w[0]:
                best_w = (wdt, ang_c, np.ptp(xr[:, 1]))
        _, ang, length = best_w
        if length < min_len_mm * px:
            continue
        x0, y0 = xs.min(), ys.min()
        x1, y1 = xs.max() + 1, ys.max() + 1
        m = 6
        crop = img_bgr[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
        cmask = (lab[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m] == k).astype(np.uint8) * 255
        h, w = crop.shape[:2]
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        cos, sin = abs(rot[0, 0]), abs(rot[0, 1])
        nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
        rot[0, 2] += nw / 2 - w / 2
        rot[1, 2] += nh / 2 - h / 2
        crop = cv2.warpAffine(crop, rot, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=BACKING_RGB[::-1])
        cmask = cv2.warpAffine(cmask, rot, (nw, nh), flags=cv2.INTER_NEAREST) > 127
        cmask = fill_holes(cmask)
        ys2, xs2 = np.nonzero(cmask)
        crop = crop[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1].copy()
        cmask = cmask[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
        crop[~cmask] = BACKING_RGB[::-1]
        piece = cv2.copyMakeBorder(crop, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=BACKING_RGB[::-1])
        out.append({"piece": cv2.rotate(piece, cv2.ROTATE_90_CLOCKWISE), "mask": cmask,
                    "centroid": (float(cents[k][0]), float(cents[k][1])), "angle": float(ang),
                    "width_px": float(cmask.sum(axis=1)[cmask.any(axis=1)].mean()), "area": int(area)})
    widths = np.array([o["width_px"] for o in out]) if out else np.zeros(0)
    if len(widths) >= 3:
        for o in out:
            o["maybe_merged"] = bool(o["width_px"] > 1.8 * np.median(widths))
    return sorted(out, key=lambda o: (o["centroid"][0], o["centroid"][1]))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    m = np.pad(mask.astype(np.uint8), 1)
    ff = m.copy()
    cv2.floodFill(ff, None, (0, 0), 1)
    holes = ff == 0
    return (m.astype(bool) | holes)[1:-1, 1:-1]


# ----------------------------------------------------------------------------- decoding

def piece_mask(piece_bgr: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(piece_bgr.astype(np.float32) - np.array(BACKING_RGB[::-1], np.float32), axis=2)
    return d > 45


def decode_back(piece_bgr: np.ndarray, dpi: int = 300) -> dict:
    """Read the position code from the back of one strip (contract frame: strip length
    along the columns). Returns page number, x range in back-page mm, which end is the
    page top, and quality figures; `ok` is False when the copies disagree or a CRC fails."""
    px = dpi / MM_PER_INCH
    mask = piece_mask(piece_bgr)
    g = cv2.cvtColor(piece_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cols = np.nonzero(mask.sum(axis=0) > 3)[0]
    if len(cols) < 50 * px:
        return {"ok": False, "why": "too short"}
    c0, c1 = cols.min(), cols.max()
    inner = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    white = np.percentile(g[inner], 90) if inner.any() else 255.0
    dark = np.where(inner, 1 - g / max(white, 1), np.nan)
    with np.errstate(all="ignore"):
        prof = np.nanmean(dark, axis=0)
    prof = np.nan_to_num(prof, nan=0.0)

    def sample(arr: np.ndarray, y_mm: float, half_mm: float, top: str, shift_px: float) -> np.ndarray | float:
        """Mean darkness over page rows [y-half, y+half] mm, measured from the top end."""
        a = y_mm * px + shift_px
        lo, hi = int(round(a - half_mm * px)), int(round(a + half_mm * px))
        if top == "left":
            idx = np.arange(c0 + lo, c0 + hi)
        else:
            idx = np.arange(c1 - hi, c1 - lo)
        idx = idx[(idx >= 0) & (idx < arr.shape[-1])]
        if len(idx) == 0:
            return np.nan
        return np.nanmean(arr[..., idx], axis=-1)

    B = bands()
    best = None
    for top in ("left", "right"):
        for y0 in COPY_Y_MM:
            for s in np.arange(-3.0, 9.01, 0.25):   # mm of page top torn off / ragged
                shift = -s * px
                black = [sample(prof, y0 + (a + b) / 2, (b - a) / 2 - 0.4, top, shift)
                         for n, a, b in B if n in ("ref", "end")]
                whites = [sample(prof, y0 + REF_MM + WHITE_MM / 2, 1.0, top, shift)]
                whites += [sample(prof, y0 + b + GAP_MM / 2, 0.3, top, shift) for n, a, b in B[1:-1]]
                if any(np.isnan(black)) or np.isnan(whites).all():
                    continue
                score = float(np.nanmean(black) - np.nanmean(whites))
                if best is None or score > best[0]:
                    best = (score, top, y0, s)
    if best is None:
        return {"ok": False, "why": "no reference band"}
    _, top, _, _ = best
    # read every copy with the chosen direction, refining its own offset
    reads = []
    for y0 in COPY_Y_MM:
        cand = []
        for s in np.arange(-3.0, 9.01, 0.1):
            shift = -s * px
            black = sample(prof, y0 + REF_MM / 2, REF_MM / 2 - 0.4, top, shift)
            endb = [n for n in B if n[0] == "end"][0]
            black2 = sample(prof, y0 + (endb[1] + endb[2]) / 2, END_MM / 2 - 0.4, top, shift)
            wh = sample(prof, y0 + REF_MM + WHITE_MM / 2, 1.0, top, shift)
            if np.isnan(black) or np.isnan(black2) or np.isnan(wh):
                continue
            cand.append((min(black, black2) - wh, s))
        if not cand:
            continue
        contrast, s = max(cand)
        if contrast < 0.08:
            continue
        shift = -s * px
        b_lvl = sample(prof, y0 + REF_MM / 2, REF_MM / 2 - 0.4, top, shift)
        w_lvl = sample(prof, y0 + REF_MM + WHITE_MM / 2, 1.0, top, shift)
        thr = (b_lvl + w_lvl) / 2
        bits, margins = [], []
        for n, a, b in B:
            if n[0] == "p":
                v = sample(prof, y0 + (a + b) / 2, (b - a) / 2 - 0.5, top, shift)
                bits.append(int(v > thr)); margins.append(abs(v - thr) / (b_lvl - w_lvl))
        word = int("".join(map(str, bits)), 2)
        page_no, crc = word >> CRC_BITS, word & 0xF
        # x code per row across the strip
        xs_bands = [(a, b) for n, a, b in B if n[0] == "x"]
        cover = np.min([np.asarray(sample(inner.astype(np.float32), y0 + (a + b) / 2, (b - a) / 2 - 0.5, top, shift))
                        for a, b in xs_bands], axis=0)
        rows = np.nonzero(cover > 0.95)[0]
        code = np.zeros(len(rows), np.int64)
        for a, b in xs_bands:
            v = np.asarray(sample(dark, y0 + (a + b) / 2, (b - a) / 2 - 0.5, top, shift))
            code = (code << 1) | (v[rows] > thr).astype(np.int64)
        cells = ungray(code).astype(np.float64)
        fit = None
        for sign in (1, -1):        # cells ~ a + slope * row, |slope| = 1 / cell size in px
            slope = sign / (CELL_MM * px)
            a0 = np.median(cells - slope * rows) if len(rows) else 0.0
            n_in = int((np.abs(cells - (a0 + slope * rows)) < 1.5).sum())
            if fit is None or n_in > fit[2]:
                fit = (sign, a0, n_in)
        x_mm = None
        if len(rows) >= 5 and fit[2] > 0.5 * len(rows):
            sign, a0, _ = fit
            ends = [(a0 + sign / (CELL_MM * px) * r) * CELL_MM for r in (rows.min(), rows.max())]
            x_mm = (min(ends), max(ends) + CELL_MM, sign, fit[2] / len(rows))
        reads.append({"page_no": page_no, "crc_ok": crc == crc4(page_no), "x": x_mm,
                      "contrast": float(b_lvl - w_lvl), "min_margin": float(min(margins)), "offset_mm": float(s)})
    good = [r for r in reads if r["crc_ok"]]
    if not good:
        return {"ok": False, "why": "no copy passed the CRC", "n_copies": len(reads)}
    pages = {r["page_no"] for r in good}
    xs = [r["x"] for r in good if r["x"] is not None]
    if not xs:
        return {"ok": False, "why": "x code unreadable", "page_no": good[0]["page_no"]}
    x0 = float(np.median([x[0] for x in xs]))
    x1 = float(np.median([x[1] for x in xs]))
    return {"ok": len(pages) == 1, "page_no": good[0]["page_no"],
            "copies": len(reads), "copies_agree": len(pages) == 1, "crc_ok_copies": len(good),
            "x_copies": len(xs), "x_spread_mm": float(np.ptp([x[0] for x in xs])) if len(xs) > 1 else 0.0,
            "page_top": top, "x0_mm": x0, "x1_mm": x1,
            "inlier_rows": float(min(x[3] for x in xs)), "contrast": min(r["contrast"] for r in good),
            "min_margin": min(r["min_margin"] for r in good),
            "why": "" if len(pages) == 1 else f"copies disagree: {sorted(pages)}"}


# ----------------------------------------------------------------------------- linking

def edge_profiles(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top and bottom edge row per column (contract frame), high-passed to keep the fray."""
    cols = np.nonzero(mask.any(axis=0))[0]
    m = mask[:, cols]
    top = np.argmax(m, axis=0).astype(np.float32)
    bot = (m.shape[0] - 1 - np.argmax(m[::-1], axis=0)).astype(np.float32)

    def hp(v):
        return v - cv2.GaussianBlur(v.reshape(1, -1), (0, 0), 25).ravel()
    return hp(top), hp(bot), cols


def link_score(front: np.ndarray, back: np.ndarray, max_shift: int = 60) -> tuple[float, str]:
    """How well a back piece's outline matches a front piece's, over the two ways a strip
    can be turned over (about its long axis: rows mirrored; about its short axis: columns
    mirrored). Masks in the contract frame. Returns (correlation, transform)."""
    ft, fb, _ = edge_profiles(front)
    best = (-1.0, "")
    for name, m in (("flip_rows", back[::-1]), ("flip_cols", back[:, ::-1])):
        bt, bb, _ = edge_profiles(m)
        for s in range(-max_shift, max_shift + 1, 1):
            a0, b0 = max(0, s), max(0, -s)
            n = min(len(ft) - a0, len(bt) - b0)
            if n < 200:
                continue
            x = np.concatenate([ft[a0:a0 + n], fb[a0:a0 + n]])
            y = np.concatenate([bt[b0:b0 + n], bb[b0:b0 + n]])
            c = float(np.corrcoef(x, y)[0, 1])
            if c > best[0]:
                best = (c, name)
    return best


# ----------------------------------------------------------------------------- dataset from scans

def build(scans: Path, registry_path: Path, out: Path, dpi: int = 300, seed: int = 0,
          min_link: float = 0.5) -> dict:
    """Segment front and back scans, link backs to fronts, decode the backs, and write
    the dataset: pieces from the fronts only, ground truth from the backs."""
    registry = json.loads(Path(registry_path).read_text())
    fronts = sorted(scans.glob("front_*.*"))
    px = dpi / MM_PER_INCH
    ids = random.Random(seed)
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    report = {"sheets": [], "unlinked": [], "undecoded": []}
    rec = []    # (pid, page_no, x0_front_mm, x1_front_mm, flipped)
    for f in fronts:
        tag = f.stem.split("_", 1)[1]
        backs = sorted(scans.glob(f"back_{tag}.*"))
        fimg = cv2.imread(str(f))
        fsegs = segment_scan(fimg, dpi)
        bsegs = segment_scan(cv2.imread(str(backs[0])), dpi) if backs else []
        cost = np.ones((len(fsegs), len(bsegs)))
        how = {}
        for i, fs in enumerate(fsegs):
            fm = piece_mask(fs["piece"])
            for j, bs in enumerate(bsegs):
                # position prior: the sandwich is turned over left-right
                fx = fs["centroid"][0] / fimg.shape[1]
                bx = 1 - bs["centroid"][0] / fimg.shape[1]
                if abs(fx - bx) > 0.15:
                    continue
                c, t = link_score(fm, piece_mask(bs["piece"]))
                cost[i, j], how[i, j] = 1 - c, t
        ri, ci = linear_sum_assignment(cost) if len(fsegs) and len(bsegs) else ([], [])
        sheet = {"front": f.name, "n_front": len(fsegs), "n_back": len(bsegs), "links": []}
        linked = {}
        for i, j in zip(ri, ci):
            if 1 - cost[i, j] >= min_link:
                linked[i] = j
                others = np.delete(cost[i], j)
                margin = float((others.min() if len(others) else 1.0) - cost[i, j])
                sheet["links"].append({"front": int(i), "back": int(j), "score": float(1 - cost[i, j]),
                                       "margin": margin, "turn": how[i, j]})
        for i, fs in enumerate(fsegs):
            pid = f"{ids.getrandbits(48):012x}"
            cv2.imwrite(str(out / "pieces" / f"{pid}.jpg"), fs["piece"], [cv2.IMWRITE_JPEG_QUALITY, 95])
            if i not in linked:
                report["unlinked"].append({"pid": pid, "sheet": f.name, "segment": i})
                rec.append((pid, None, None, None, None, f.name, i))
                continue
            d = decode_back(bsegs[linked[i]]["piece"], dpi)
            if not d["ok"]:
                report["undecoded"].append({"pid": pid, "sheet": f.name, "segment": i, "why": d.get("why")})
                rec.append((pid, None, None, None, None, f.name, i))
                continue
            turn = how[i, linked[i]]
            # page top seen on the back -> on the front: same column side if the strip was
            # turned about its long axis (rows mirrored), opposite side otherwise
            back_top = d["page_top"]
            front_top = back_top if turn == "flip_rows" else ("left" if back_top == "right" else "right")
            flipped = front_top == "left"          # unflipped contract pieces have the page top at the right
            w_mm = registry["pages"][str(d["page_no"])]["w_mm"]
            rec.append((pid, d["page_no"], w_mm - d["x1_mm"], w_mm - d["x0_mm"], flipped, f.name, i))
        report["sheets"].append(sheet)

    # ground truth: order by x on each page; a gap wider than half a strip means a missing piece
    pieces, pages, missing = {}, {}, []
    by_page: dict[int, list] = {}
    for r in rec:
        if r[1] is not None:
            by_page.setdefault(r[1], []).append(r)
    for page_no, rs in sorted(by_page.items()):
        meta = registry["pages"][str(page_no)]
        rs.sort(key=lambda r: (r[2] + r[3]) / 2)
        widths = np.array([r[3] - r[2] for r in rs])
        wmed = float(np.median(widths))
        strip_ids: list[str | None] = []
        prev_x1 = 0.0
        slots = []
        for r in rs:
            n_gap = int(round((r[2] - prev_x1) / wmed)) if r[2] - prev_x1 > 0.5 * wmed else 0
            slots += [None] * n_gap
            slots.append(r)
            prev_x1 = r[3]
        tail = int(round((meta["w_mm"] - prev_x1) / wmed)) if meta["w_mm"] - prev_x1 > 0.5 * wmed else 0
        slots += [None] * tail
        n = len(slots)
        for k, r in enumerate(slots):
            if r is None:
                strip_ids.append(None)
                missing.append({"page_id": meta["page_id"], "doc_id": meta["doc_id"], "strip_index": k,
                                "reason": "no piece decoded for this x range (lost, unlinked or undecoded)"})
                continue
            pid = r[0]
            pieces[pid] = PieceTruth(pid, meta["doc_id"], meta["page_id"], k, n, bool(r[4]), 0.0,
                                     r[2] * px, r[3] * px,
                                     "page_edge" if k == 0 else "unknown",
                                     "page_edge" if k == n - 1 else "unknown", 0.0)
            strip_ids.append(pid)
        pages[meta["page_id"]] = PageTruth(meta["page_id"], meta["doc_id"], meta.get("text", ""),
                                           int(round(meta["w_mm"] * px)), int(round(meta["h_mm"] * px)),
                                           strip_ids)
    orphans = [r[0] for r in rec if r[1] is None]
    # pieces without ground truth still go to the solver; they form a page of their own
    # (one single-piece page each: they form no true pairs, so they can only cost accuracy)
    for k, pid in enumerate(orphans):
        pieces[pid] = PieceTruth(pid, "_unknown", f"_unknown/p{k}", 0, 1, False, 0.0, 0, 0,
                                 "page_edge", "page_edge", 0.0)
        pages[f"_unknown/p{k}"] = PageTruth(f"_unknown/p{k}", "_unknown", "", 0, 0, [pid])
    gt = GroundTruth(CONTRACT_VERSION, pieces, pages, missing)
    gt.save(out / "ground_truth.json")
    manifest = {"version": CONTRACT_VERSION,
                "scenario": {"mode": "strip_shredder", "dpi": dpi, "flips_possible": True,
                             "pieces_may_be_missing": True, "cut_direction": "vertical",
                             "source": "physical blind test (real shredder, flatbed scans)"},
                "pieces": [{"id": pid, "file": f"pieces/{pid}.jpg"} for pid in sorted(pieces)]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    report["n_pieces"] = len(pieces)
    report["n_unlinked"] = len(report["unlinked"])
    report["n_undecoded"] = len(report["undecoded"])
    report["piece_sheet"] = {r[0]: [r[5], r[6]] for r in rec}
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    return report


# ----------------------------------------------------------------------------- simulation hooks

def phone_capture(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A phone photo of the sheet instead of a flatbed scan: perspective, uneven light,
    lower effective resolution. float RGB in and out, same size."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jit = rng.uniform(-0.03, 0.03, (4, 2)) * np.array([w, h])
    dst = (src + jit).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    bg = np.median(img[:20].reshape(-1, 3), axis=0)
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=bg.tolist())
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    vig = 1 - rng.uniform(0.15, 0.35) * (((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2) * 2
    grad = 1 + rng.uniform(-0.12, 0.12) * (xx / w - 0.5) + rng.uniform(-0.12, 0.12) * (yy / h - 0.5)
    out *= (vig * grad)[..., None]
    f = rng.uniform(0.55, 0.8)
    small = cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return out, H


def lay_out_and_scan(pending: list, pieces: dict, out: Path, p, rng: np.random.Generator,
                     damage: dict | None = None) -> dict[str, str]:
    """Simulator side (strip.shredder with per_scan > 1 or backs): lay the strips on a
    flatbed, several per sheet, scan, and cut them back out with segment_scan, so piece
    segmentation is part of the test. Damage options: strips touching or overlapping a
    neighbour (overlap_prob), running off the glass (truncate_prob), and phone capture
    of the whole sheet (phone_prob). With p.backs, also scan the sandwich turned over
    (back_XXXX.jpg). Returns {piece id: reason} for strips segmentation lost."""
    from .. import shredder as sh
    damage = {} if damage is None else damage
    px = p.dpi / MM_PER_INCH
    bed_w, bed_h = int(216 * px), int(356 * px)
    fdir = out / "flatbed"
    fdir.mkdir(parents=True, exist_ok=True)
    order = list(range(len(pending)))
    rng.shuffle(order)
    per = max(1, p.per_scan)
    bg = np.array(sh.SCAN_BACKINGS[p.scan_backing], np.float32)
    layout, lost = {}, {}
    queue = [pending[i] for i in order]
    sheet_no = 0
    while queue:
        sheet_no += 1
        group, queue = queue[:per], queue[per:]
        front = np.empty((bed_h, bed_w, 3), np.float32); front[:] = bg
        backc = np.empty((bed_h, bed_w, 3), np.float32); backc[:] = bg
        fa = np.zeros((bed_h, bed_w), np.float32)
        ba = np.zeros((bed_h, bed_w), np.float32)
        x = int(rng.uniform(6, 12) * px)
        placed = []
        for s in group:
            bgra = cv2.imread(s.path, cv2.IMREAD_UNCHANGED)
            rgb = bgra[..., 2::-1].astype(np.float32)
            a = bgra[..., 3].astype(np.float32) / 255
            back = None if s.back_path is None else cv2.imread(s.back_path)[..., ::-1].astype(np.float32)
            if s.flip:
                rgb, a = rgb[::-1, ::-1], a[::-1, ::-1]
                back = None if back is None else back[::-1, ::-1]
            ang = float(rng.uniform(-p.skew_deg, p.skew_deg)) * 2
            r1 = sh.rotate_skew(np.ascontiguousarray(rgb), ang, (0, 0, 0))
            a1 = sh.rotate_skew(np.ascontiguousarray(a), ang, 0)
            hh, ww = a1.shape
            if hh > bed_h:            # longer than the glass: scanned in what fits
                r1, a1, hh = r1[:bed_h], a1[:bed_h], bed_h
                damage.setdefault(s.pid, {})["truncated_px"] = int(a.shape[0] - bed_h)
            if placed and x + ww > bed_w - 6 * px:
                break
            y = int(rng.uniform(0, max(1, bed_h - hh)))
            trunc = 0
            if p.truncate_prob > 0 and rng.random() < p.truncate_prob:   # runs off the glass
                trunc = int(rng.uniform(5, 40) * px)
                y = bed_h - hh + trunc
                damage.setdefault(s.pid, {})["truncated_px"] = trunc
            yy0, yy1 = y, min(bed_h, y + hh)
            region = (slice(yy0, yy1), slice(x, x + ww))
            r1c, a1c = r1[:yy1 - yy0], a1[:yy1 - yy0]
            front[region] = front[region] * (1 - a1c[..., None]) + r1c * a1c[..., None]
            fa[region] = np.maximum(fa[region], a1c)
            if back is not None:
                # turned over left-right: the strip's back, mirrored position, slight shift
                angb = -ang + rng.normal(0, 0.3)
                b1 = sh.rotate_skew(np.ascontiguousarray(back[:, ::-1]), angb, (0, 0, 0))
                ab = sh.rotate_skew(np.ascontiguousarray(a[:, ::-1]), angb, 0)
                hb, wb = ab.shape
                xb = int(np.clip(bed_w - x - ww + rng.normal(0, 1.5 * px), 0, bed_w - wb))
                yb = int(np.clip(y + rng.normal(0, 1.5 * px), 0, max(0, bed_h - hb)))
                hb = min(hb, bed_h - yb)
                reg = (slice(yb, yb + hb), slice(xb, xb + wb))
                backc[reg] = backc[reg] * (1 - ab[:hb, :, None]) + b1[:hb] * ab[:hb, :, None]
                ba[reg] = np.maximum(ba[reg], ab[:hb])
            placed.append((s, x + ww / 2, (yy0 + yy1) / 2, ang))
            gap = rng.uniform(5, 14) * px
            if p.overlap_prob > 0 and rng.random() < p.overlap_prob:      # next one touches or overlaps
                gap = -rng.uniform(0, 2) * px
                damage.setdefault(s.pid, {})["overlap_next"] = True
            x += ww + int(gap)
        queue = group[len(placed):] + queue      # strips that did not fit go to the next sheet
        tag = f"{sheet_no:04d}"
        phone = p.phone_prob > 0 and rng.random() < p.phone_prob
        for name, img, alpha in (("front", front, fa), ("back", backc, ba)):
            if name == "back" and not p.backs:
                continue
            look = sh.scan_look(rng, p)
            comp = sh.compose(img, alpha, bg, p)
            if phone and name == "front":
                comp, _ = phone_capture(comp, rng)
                look["jpeg"] = int(rng.integers(75, 88))
            scanned = sh.scan_image(comp, look, p, rng)
            cv2.imwrite(str(fdir / f"{name}_{tag}.jpg"), scanned[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        segs = segment_scan(cv2.imread(str(fdir / f"front_{tag}.jpg")), p.dpi)
        claimed: dict[int, list[int]] = {}
        for seg_i, seg in enumerate(segs):
            cx, cy = seg["centroid"]
            d = [abs(cx - px_) + 0.2 * abs(cy - py_) for _, px_, py_, _ in placed]
            claimed.setdefault(int(np.argmin(d)), []).append(seg_i)
        for k, (s, cx, cy, ang) in enumerate(placed):
            if s.pid not in pieces:
                continue
            if k not in claimed:      # merged into a neighbour's segment, or lost
                layout[s.pid] = {"sheet": tag, "segment": None, "lost": True}
                lost[s.pid] = "lost in flatbed segmentation (merged with a touching strip)"
                continue
            seg_i = max(claimed[k], key=lambda i: segs[i]["area"])
            seg = segs[seg_i]
            cv2.imwrite(str(out / "pieces" / f"{s.pid}.jpg"), seg["piece"], [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_quality])
            pieces[s.pid].skew_deg = ang
            layout[s.pid] = {"sheet": tag, "segment": seg_i, "x": cx, "y": cy, "angle": ang, "phone": phone}
            if phone:
                damage.setdefault(s.pid, {})["capture"] = "phone"
            if seg.get("maybe_merged"):
                damage.setdefault(s.pid, {})["merged_segment"] = True
        # a segment covering two strips: the other strip's id is recorded on the survivor
        for pid, why in lost.items():
            v = layout.get(pid, {})
            if v.get("sheet") == tag:
                for s, *_ in placed:
                    if layout.get(s.pid, {}).get("segment") is not None and abs(
                            [q for q in placed if q[0].pid == pid][0][1] - layout[s.pid]["x"]) < 300:
                        damage.setdefault(s.pid, {}).setdefault("merged_with", []).append(pid)
                        break
    (fdir / "layout.json").write_text(json.dumps(layout, indent=1))
    return lost


# ----------------------------------------------------------------------------- checks

def selftest(dataset: Path) -> dict:
    """Run build() on a simulated flatbed dataset and compare its ground truth with the
    simulator's. Needs strip.shredder --per-scan N --backs true."""
    fdir = dataset / "flatbed"
    work = dataset.parent / (dataset.name + "_from_scans")
    rep = build(fdir, fdir / "registry.json", work)
    sim = GroundTruth.load(dataset / "ground_truth.json")
    layout = json.loads((fdir / "layout.json").read_text())
    by_seg = {(v["sheet"], v["segment"]): pid for pid, v in layout.items() if v.get("segment") is not None}
    built = GroundTruth.load(work / "ground_truth.json")
    ok_page = ok_flip = ok_nbr = n = 0
    sim_next = {}
    for pg in sim.pages.values():
        pres = [s for s in pg.strip_ids if s is not None]
        sim_next.update({a: b for a, b in zip(pres, pres[1:])})
    b2s = {}
    for bpid, (sheet, seg) in rep["piece_sheet"].items():
        tag = sheet.split("_", 1)[1].split(".")[0]
        if (tag, seg) in by_seg:
            b2s[bpid] = by_seg[(tag, seg)]
    for pg in built.pages.values():
        pres = [s for s in pg.strip_ids if s is not None]
        for a, b in zip(pres, pres[1:]):
            if a in b2s and b in b2s:
                ok_nbr += sim_next.get(b2s[a]) == b2s[b]
    n_pairs = sum(max(0, len([s for s in pg.strip_ids if s]) - 1) for pg in built.pages.values()
                  if not pg.page_id.startswith("_unknown"))
    for bpid, t in built.pieces.items():
        if bpid not in b2s or t.doc_id == "_unknown":
            continue
        st = sim.pieces[b2s[bpid]]
        n += 1
        ok_page += st.page_id == t.page_id
        ok_flip += st.flipped == t.flipped
    res = {"pieces_scanned": len(built.pieces), "with_truth": n,
           "unlinked": rep["n_unlinked"], "undecoded": rep["n_undecoded"],
           "page_correct": ok_page / max(n, 1), "flip_correct": ok_flip / max(n, 1),
           "neighbour_pairs_agree": ok_nbr / max(n_pairs, 1), "built": str(work)}
    (dataset / "selftest.json").write_text(json.dumps(res, indent=1))
    return res


def leaktest(dataset: Path, registry_path: Path, dpi: int = 300, n_null: int = 300, seed: int = 0) -> dict:
    """Does the back code show through on the fronts? For every front piece with known
    position, the paper brightness (ink excluded) is averaged over each page-code band.
    The statistic is the mean, over pieces, of (bands whose bit is 0) - (bands whose bit
    is 1) under the page's true code. Page content also varies with height, so the null
    distribution comes from the same pieces read with random wrong codes; the leak is
    real only if the true code stands out (permutation p-value)."""
    gt = GroundTruth.load(dataset / "ground_truth.json")
    reg = json.loads(Path(registry_path).read_text())
    page_no = {v["page_id"]: int(k) for k, v in reg["pages"].items()}
    px = dpi / MM_PER_INCH
    nb = PAGE_BITS + CRC_BITS
    rows = []        # (page_no, band brightness per [copy, bit])
    for pid, t in gt.pieces.items():
        if t.page_id not in page_no:
            continue
        im = cv2.imread(str(dataset / "pieces" / f"{pid}.jpg"))
        if t.flipped:
            im = cv2.rotate(im, cv2.ROTATE_180)
        mask = piece_mask(im)
        inner = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ok = inner & (g > 170)                      # paper only
        cols = np.nonzero(mask.any(axis=0))[0]
        c1 = cols.max()                              # page top at the right in the contract frame
        vals = np.full((len(COPY_Y_MM), nb), np.nan)
        for ci, y0 in enumerate(COPY_Y_MM):
            for name, a, b in bands():
                if name[0] != "p":
                    continue
                lo, hi = int(c1 - (y0 + b) * px), int(c1 - (y0 + a) * px)
                if hi <= 0:
                    continue
                sel = ok[:, max(lo, 0):hi]
                if sel.sum() >= 50:
                    vals[ci, int(name[1:])] = float(g[:, max(lo, 0):hi][sel].mean())
        rows.append((page_no[t.page_id], vals))
    if not rows:
        return {"pieces": 0, "verdict": "no pieces with known pages"}

    def stat(code_of) -> float:
        d = []
        for pn, vals in rows:
            word = code_of(pn)
            bits = np.array([(word >> (nb - 1 - i)) & 1 for i in range(nb)], bool)
            on, off = vals[:, bits], vals[:, ~bits]
            if np.isfinite(on).any() and np.isfinite(off).any():
                d.append(np.nanmean(off) - np.nanmean(on))
        return float(np.mean(d)) if d else float("nan")

    true = stat(page_word)
    rng = np.random.default_rng(seed)
    pages = sorted({pn for pn, _ in rows})
    null = []
    for _ in range(n_null):
        fake = {pn: page_word(int(rng.integers(1, 2 ** PAGE_BITS))) for pn in pages}
        null.append(stat(lambda pn: fake[pn]))
    null = np.array(null)
    p = float((np.sum(np.abs(null) >= abs(true)) + 1) / (len(null) + 1))
    return {"pieces": len(rows), "pages": len(pages), "mean_grey_difference": round(true, 3),
            "null_sd": round(float(null.std()), 3), "p_value": round(p, 4),
            "verdict": "leak" if p < 0.01 else "no measurable leak"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("backs", help="make the duplex print file and the page registry")
    a.add_argument("pdfs", type=Path); a.add_argument("out_dir", type=Path)
    b = sub.add_parser("build", help="dataset from front/back flatbed scans")
    b.add_argument("scans", type=Path); b.add_argument("registry", type=Path); b.add_argument("out", type=Path)
    b.add_argument("--dpi", type=int, default=300); b.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("selftest", help="end-to-end check on a simulated flatbed dataset")
    c.add_argument("dataset", type=Path)
    d = sub.add_parser("leaktest", help="does the back code show through on the fronts?")
    d.add_argument("dataset", type=Path); d.add_argument("registry", type=Path)
    args = ap.parse_args()
    if args.cmd == "backs":
        pdfs = sorted(args.pdfs.glob("*.pdf")) if args.pdfs.is_dir() else [args.pdfs]
        reg = make_backs(pdfs, args.out_dir)
        print(f"{len(reg['pages'])} pages -> {args.out_dir / 'duplex.pdf'} (print duplex, long-edge flip)")
    elif args.cmd == "build":
        rep = build(args.scans, args.registry, args.out, args.dpi, args.seed)
        print(json.dumps({k: rep[k] for k in ("n_pieces", "n_unlinked", "n_undecoded")}))
    elif args.cmd == "selftest":
        print(json.dumps(selftest(args.dataset), indent=1))
    else:
        print(json.dumps(leaktest(args.dataset, args.registry), indent=1))


if __name__ == "__main__":
    main()

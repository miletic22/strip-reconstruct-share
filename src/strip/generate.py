"""Cut PDFs into horizontal strips the way a guillotine paper cutter does, then
"scan" each strip with the artifacts a flatbed scanner adds.

Physical effects modelled:
  - stack cutting: every page in a stack shares cut positions and blade angle,
    offset by how badly the stack was squared up (misalign_mm)
  - blade angle and slight wobble, so cuts are not perfectly horizontal
  - torn fibres along the cut edge, which destroy a few pixels of content
  - optional kerf (material removed by the blade; ~0 for a guillotine)
  - paper tint from a few shared stocks, scan skew, 180° flips, sensor noise, blur, JPEG
  - dropped pieces (lost on the floor, or withheld)

Synthetic data is for development and ablations. Reported numbers should also
come from real cut-and-scanned paper (see model1_reassembly/docs/physical_protocol.md).
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from .contract import CONTRACT_VERSION, GroundTruth, PageTruth, PieceTruth

MM_PER_INCH = 25.4
INK_LEVEL = 160            # gray value below which a pixel counts as ink
BACKING_RGB = (38, 72, 150)  # matte blue card: separable from both paper and ink by colour


@dataclass
class Params:
    dpi: int = 200
    strip_mm: float = 20.0         # mean strip height
    mode: str = "stack"            # "stack" | "individual"
    stack_size: int = 50           # pages cut together in stack mode
    misalign_mm: float = 0.7       # per-page offset within a stack (std)
    blade_deg: float = 0.15        # blade angle (std)
    edge_damage_px: float = 2.0    # max fibre tear depth at each cut edge
    kerf_px: float = 0.0
    skew_deg: float = 2.0          # scan skew, uniform in ±skew_deg
    flip_prob: float = 0.0
    drop_frac: float = 0.0
    noise_sigma: float = 3.0
    blur_sigma: float = 0.6
    jpeg_quality: int = 85
    paper_stocks: int = 3          # documents share a few reams of paper, not one each
    max_pages_per_doc: int | None = None
    seed: int = 0


def render(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def paper(img: np.ndarray, tint: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tint the paper and add low-frequency fibre texture."""
    h, w = img.shape[:2]
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3) * 6
    out = img.astype(np.float32) * tint[None, None, :] + tex[..., None]
    return np.clip(out, 0, 255)


def cut_line(base: float, slope: float, w: int, rng: np.random.Generator) -> np.ndarray:
    """y position of a cut for every column: tilt plus a slow wobble."""
    x = np.arange(w) - w / 2
    wobble = 0.4 * np.sin(2 * np.pi * x / rng.uniform(300, 900) + rng.uniform(0, 2 * np.pi))
    return base + slope * x + wobble


def tear(w: int, depth: float, rng: np.random.Generator) -> np.ndarray:
    """Per-column fibre tear depth: a clipped random walk."""
    if depth <= 0:
        return np.zeros(w)
    walk = np.cumsum(rng.normal(0, 0.35, w))
    walk -= np.minimum.accumulate(walk)  # keep it loosely bounded
    return np.clip(np.abs(walk), 0, depth) + rng.uniform(0, 0.5, w)


def edge_kind(gray_ink: np.ndarray, y: float, px_per_mm: float) -> str:
    """Does the cut at row y go through text, between lines, or through blank paper?"""
    h = gray_ink.shape[0]
    r = int(round(y))
    band = gray_ink[max(0, r - 1):min(h, r + 2)]
    if band.size and band.mean(axis=1).max() > 0.002:
        return "text"
    reach = int(6 * px_per_mm)
    near = gray_ink[max(0, r - reach):min(h, r + reach)]
    return "between_lines" if near.size and near.mean(axis=1).max() > 0.002 else "blank"


def stack_cuts(page_h_mm: float, p: Params, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Cut positions (mm from top) and blade slopes shared by one stack."""
    n = max(1, int(round(page_h_mm / p.strip_mm)) - 1)
    pos = np.linspace(0, page_h_mm, n + 2)[1:-1]
    pos = pos + rng.uniform(-0.15, 0.15, n) * p.strip_mm
    slopes = np.tan(np.radians(rng.normal(0, p.blade_deg, n)))
    return np.sort(pos), slopes


def individual_cuts(page_h_mm: float, p: Params, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    pos, y = [], 0.0
    while True:
        y += p.strip_mm * rng.uniform(0.6, 1.4)
        if y > page_h_mm - 0.4 * p.strip_mm:
            break
        pos.append(y)
    pos = np.array(pos or [page_h_mm / 2])
    return pos, np.tan(np.radians(rng.normal(0, p.blade_deg, len(pos))))


def scan(strip: np.ndarray, mask: np.ndarray, skew: float, flip: bool, p: Params,
         rng: np.random.Generator) -> np.ndarray:
    """Lay the strip on a dark scanner backing, rotate, add sensor noise and blur."""
    bg = np.array(BACKING_RGB, np.float32)
    m = 30
    h, w = strip.shape[:2]
    canvas = np.empty((h + 2 * m, w + 2 * m, 3), np.float32)
    canvas[:] = bg
    canvas[m:m + h, m:m + w][mask] = strip[mask]
    angle = skew + (180.0 if flip else 0.0)
    ch, cw = canvas.shape[:2]
    rot = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0)
    cos, sin = abs(rot[0, 0]), abs(rot[0, 1])
    nw, nh = int(ch * sin + cw * cos), int(ch * cos + cw * sin)
    rot[0, 2] += nw / 2 - cw / 2
    rot[1, 2] += nh / 2 - ch / 2
    out = cv2.warpAffine(canvas, rot, (nw, nh), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=bg.tolist())
    if p.blur_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), p.blur_sigma)
    out += rng.normal(0, p.noise_sigma, out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def shred_page(img: np.ndarray, cuts_px: np.ndarray, slopes: np.ndarray, p: Params,
               rng: np.random.Generator):
    """Yield (strip_index, pixels, mask, y_top, y_bottom, top_kind, bottom_kind, ink)."""
    h, w = img.shape[:2]
    px_per_mm = p.dpi / MM_PER_INCH
    gray_ink = (img.mean(axis=2) < INK_LEVEL)
    lines = [np.zeros(w)] + [cut_line(c, s, w, rng) for c, s in zip(cuts_px, slopes)] + [np.full(w, float(h))]
    kinds = ["page_edge"] + [edge_kind(gray_ink, c, px_per_mm) for c in cuts_px] + ["page_edge"]
    for k in range(len(lines) - 1):
        top, bot = lines[k].copy(), lines[k + 1].copy()
        if k > 0:
            top += tear(w, p.edge_damage_px, rng) + p.kerf_px / 2
        if k < len(lines) - 2:
            bot -= tear(w, p.edge_damage_px, rng) + p.kerf_px / 2
        y0, y1 = max(0, int(np.floor(top.min()))), min(h, int(np.ceil(bot.max())))
        rows = np.arange(y0, y1)[:, None]
        mask = (rows >= top[None, :]) & (rows < bot[None, :])
        sub = img[y0:y1]
        ink = float(gray_ink[y0:y1][mask].mean()) if mask.any() else 0.0
        yield k, sub, mask, float(top.mean()), float(bot.mean()), kinds[k], kinds[k + 1], ink


def generate(pdfs: list[Path], out: Path, p: Params) -> GroundTruth:
    rng = np.random.default_rng(p.seed)
    ids = random.Random(p.seed)
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    px_per_mm = p.dpi / MM_PER_INCH

    pages = []  # (doc_id, page_index, pymupdf page loader args)
    for pdf in pdfs:
        doc_id = pdf.stem
        with pymupdf.open(pdf) as doc:
            n = len(doc) if p.max_pages_per_doc is None else min(len(doc), p.max_pages_per_doc)
            pages += [(pdf, doc_id, i) for i in range(n)]

    stocks = np.clip(np.array([0.995, 0.985, 0.96]) + rng.normal(0, 0.012, (max(1, p.paper_stocks), 3)), 0.9, 1.0)
    pieces: dict[str, PieceTruth] = {}
    page_truth: dict[str, PageTruth] = {}
    stack = None
    for n_done, (pdf, doc_id, pi) in enumerate(pages):
        with pymupdf.open(pdf) as doc:
            page = doc[pi]
            text = page.get_text()
            img = render(page, p.dpi)
        if pi == 0:  # one paper stock per document
            stock = stocks[rng.integers(len(stocks))]
            doc_tint = np.clip(stock + rng.normal(0, 0.002, 3), 0.9, 1.0)
        img = paper(img, doc_tint, rng)
        h, w = img.shape[:2]
        h_mm = h / px_per_mm

        if p.mode == "stack":
            if n_done % p.stack_size == 0:
                stack = stack_cuts(h_mm, p, rng)
            pos_mm, slopes = stack
            pos_mm = pos_mm + rng.normal(0, p.misalign_mm)
            slopes = slopes + np.tan(np.radians(rng.normal(0, 0.05)))
        else:
            pos_mm, slopes = individual_cuts(h_mm, p, rng)
        keep = (pos_mm > 2) & (pos_mm < h_mm - 2)
        cuts_px, slopes = pos_mm[keep] * px_per_mm, slopes[keep]

        page_id = f"{doc_id}/p{pi}"
        strip_ids: list[str | None] = []
        n_strips = len(cuts_px) + 1
        for k, sub, mask, yt, yb, tk, bk, ink in shred_page(img, cuts_px, slopes, p, rng):
            pid = f"{ids.getrandbits(48):012x}"
            flip = bool(rng.random() < p.flip_prob)
            skew = float(rng.uniform(-p.skew_deg, p.skew_deg))
            scanned = scan(sub, mask, skew, flip, p, rng)
            cv2.imwrite(str(out / "pieces" / f"{pid}.jpg"), scanned[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_quality])
            pieces[pid] = PieceTruth(pid, doc_id, page_id, k, n_strips, flip, skew, yt, yb, tk, bk, ink)
            strip_ids.append(pid)
        page_truth[page_id] = PageTruth(page_id, doc_id, text, h, w, strip_ids)

    missing = []
    if p.drop_frac > 0:
        drop = rng.choice(sorted(pieces), size=int(round(p.drop_frac * len(pieces))), replace=False)
        for pid in drop:
            t = pieces.pop(pid)
            (out / "pieces" / f"{pid}.jpg").unlink()
            pt = page_truth[t.page_id]
            pt.strip_ids[t.strip_index] = None
            missing.append(asdict(t))

    gt = GroundTruth(CONTRACT_VERSION, pieces, page_truth, missing)
    gt.save(out / "ground_truth.json")
    manifest = {
        "version": CONTRACT_VERSION,
        "scenario": {"mode": p.mode, "dpi": p.dpi, "flips_possible": p.flip_prob > 0,
                     "pieces_may_be_missing": p.drop_frac > 0},
        "pieces": [{"id": pid, "file": f"pieces/{pid}.jpg"} for pid in sorted(pieces)],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "generator_params.json").write_text(json.dumps(asdict(p), indent=1))
    return gt


def main() -> None:
    ap = argparse.ArgumentParser(description="Cut PDFs into scanned horizontal strips")
    ap.add_argument("pdfs", type=Path, help="a PDF or a directory of PDFs")
    ap.add_argument("out", type=Path)
    for name, default in asdict(Params()).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        elif default is None:
            ap.add_argument(flag, type=int, default=None)
        else:
            ap.add_argument(flag, type=type(default), default=default)
    args = ap.parse_args()
    pdfs = sorted(args.pdfs.glob("*.pdf")) if args.pdfs.is_dir() else [args.pdfs]
    p = Params(**{k: getattr(args, k) for k in asdict(Params())})
    gt = generate(pdfs, args.out, p)
    kinds = {}
    for t in gt.pieces.values():
        kinds[t.bottom_edge] = kinds.get(t.bottom_edge, 0) + 1
    print(f"{len(pdfs)} PDFs, {len(gt.pages)} pages -> {len(gt.pieces)} pieces "
          f"({len(gt.missing)} dropped) in {args.out}")
    print("cut edges:", {k: v for k, v in sorted(kinds.items()) if k != "page_edge"})


if __name__ == "__main__":
    main()

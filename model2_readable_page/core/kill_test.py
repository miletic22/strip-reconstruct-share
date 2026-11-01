"""Kill test for the text layer (model2_readable_page/docs/readable_pdf_investigation.md §6).

On pages of a simulated Serbian TRAINING set with no missing strips (so the
whole page is "intact"), in the TRUE order and orientation, does any placement
plus a standard OCR engine reach word recall >= 0.90?

Placements of the same scanned strips:
  clean     the source PDF page rendered at the set's dpi (ceiling, no cuts)
  compose   textsearch.compose(align=12): today's pairwise ink-profile alignment,
            strips cropped to their median edges
  anchored  cut_cost.compose_anchored: each strip against the last few placed
  oracle    each strip's full ink map (not cropped) registered to the clean
            render by template matching inside its known band (ground-truth
            y_top), then darkest-pixel composited. No real alignment can beat
            this, so oracle vs clean is the cost of the cuts themselves
            (erosion, fray, scan), and compose/anchored vs oracle is the cost
            of alignment.

Engines (--engines): tesseract (repo tessdata srp+srp_latn+eng) and paddle
(PP-OCRv5 Cyrillic and Latin recognisers, the better-scoring reading per
page); paddle needs
  uv run --no-project --python 3.12 --with paddleocr --with paddlepaddle ...

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless --with scipy \
     --with pymupdf --with rapidfuzz python model2_readable_page/core/kill_test.py \
     --set data/shred_sr_train_a --n 30 --out model2_readable_page/out_kill
Writes images, OCR text and kill_test_<engines>.json to --out; do not commit them.
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from cut_cost import ROOT, compose_anchored, ocr, score, words  # noqa: E402
from rapidfuzz import process  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402
from strip.pieces import extract, rotated  # noqa: E402
from strip.textsearch import compose, paper_gray  # noqa: E402
from strip.ocr import normalize_script  # noqa: E402


def full_gray(piece, edge_px: int = 0) -> np.ndarray:
    """Luminance over the whole crop, scaled so the paper is white; everything
    outside the cut edges is white, and nothing is cropped away at the frayed
    band. Not piece.ink: its chroma gate (meant for the blue backing) also
    removes coloured print, leaving only the letters' outlines."""
    gray = piece.rgb.mean(axis=2)
    h = gray.shape[0]
    rows = np.arange(h)[:, None]
    inside = (rows >= piece.top[None]) & (rows < piece.bottom[None])
    level = float(np.percentile(gray[inside], 75)) if inside.any() else 255.0
    out = np.where(inside, np.clip(255.0 * gray / max(level, 1.0), 0, 255), 255)
    if edge_px:
        out = _lift_edges(out, piece.top, piece.bottom, edge_px)
    return out.astype(np.uint8)


def _lift_edges(g: np.ndarray, top: np.ndarray, bottom: np.ndarray, k: int) -> np.ndarray:
    """Lighten the dark line along each cut (shadow, fray, yellowing): a pixel
    within k rows of the edge keeps its darkness only if the pixel k+1 rows
    further in is as dark, i.e. a stroke crosses the cut. A line running along
    the cut does not survive; Tesseract otherwise reads every cut as a rule."""
    g = g.copy()
    h, w = g.shape
    cols = np.arange(w)
    t = np.ceil(top).astype(int)
    b = np.floor(bottom).astype(int) - 1
    for d in range(k):
        ri, rj = np.clip(t + d, 0, h - 1), np.clip(t + k + 1, 0, h - 1)
        g[ri, cols] = np.maximum(g[ri, cols], g[rj, cols])
        ri, rj = np.clip(b - d, 0, h - 1), np.clip(b - k - 1, 0, h - 1)
        g[ri, cols] = np.maximum(g[ri, cols], g[rj, cols])
    return g


def crop_gray(piece, edge_px: int = 0) -> np.ndarray:
    """full_gray cropped to the median cut edges, as textsearch.paper_gray crops."""
    g = full_gray(piece, edge_px)
    t, b = int(np.ceil(np.median(piece.top))), int(np.floor(np.median(piece.bottom)))
    return np.ascontiguousarray(g[t:b]) if b - t > 8 else g


def compose_oracle(strips: list[np.ndarray], y_tops: list[float], clean: np.ndarray,
                   pad: int = 30, draw: list[np.ndarray] | None = None) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Register each strip to the clean render (in the strip frame: rows across
    the strips, page-top end at the last column) and composite darkest-wins."""
    F = np.ascontiguousarray(np.rot90(clean, -1))
    H, W = F.shape
    canvas = np.full((H + 2 * pad, W + 2 * pad), 255, np.uint8)
    Fp = np.full_like(canvas, 255)
    Fp[pad:pad + H, pad:pad + W] = F
    placed = []
    for i, (im, yt) in enumerate(zip(strips, y_tops)):
        h, w = im.shape
        dr = im if draw is None else draw[i]
        r0 = int(max(0, yt + pad - 25))
        r1 = int(min(canvas.shape[0], yt + pad + h + 25))
        region = Fp[r0:r1]
        if (255 - im.astype(np.float32)).sum() < 2e3 or region.shape[0] < h or region.shape[1] < w:
            y, x, s = int(yt) + pad, pad + W - w, 0.0      # blank: top-aligned default
        else:
            m = cv2.matchTemplate(255 - region, 255 - im, cv2.TM_CCOEFF_NORMED)
            _, s, _, (x, y) = cv2.minMaxLoc(m)
            y += r0
        y = max(0, min(y, canvas.shape[0] - h)); x = max(0, min(x, canvas.shape[1] - w))
        warped = _refine(Fp, im, y, x, dr) if s > 0.2 else None
        if warped is None:                             # clip: a strip may be longer than the page
            hh, ww = min(h, canvas.shape[0] - y), min(w, canvas.shape[1] - x)
            canvas[y:y + hh, x:x + ww] = np.minimum(canvas[y:y + hh, x:x + ww], dr[:hh, :ww])
        else:
            canvas = np.minimum(canvas, warped)
        placed.append((y - pad, x - pad, float(s)))
    return np.ascontiguousarray(np.rot90(canvas[pad:pad + H, pad:pad + W], 1)), placed


def _refine(Fp: np.ndarray, im: np.ndarray, y: int, x: int, draw: np.ndarray,
            seg: int = 250, reach: int = 40) -> np.ndarray | None:
    """Lengthwise stretch and shift of a strip placed at (y, x), fitted against
    the clean frame: each `seg`-px piece of the strip is matched on its own
    within `reach` px, and a robust line dx(u) = a + b*u is fitted through the
    matches. The simulated paper stretches (stretch_sd), so strips are up to
    ~1% longer or shorter than the page and one shift leaves steps of up to
    half a line at the cuts. Returns `draw` (the strip as it is to be shown) warped into the full canvas
    (white elsewhere), or None if too few pieces matched."""
    h, w = im.shape
    us, ds = [], []
    for a in range(0, w - seg // 2, seg):
        piece = im[:, a:a + seg]
        if (255 - piece.astype(np.float32)).sum() < 3e3:
            continue
        lo, r0 = max(0, x + a - reach), max(0, y - 6)
        sub = Fp[r0:y + h + 6, lo:x + a + piece.shape[1] + reach]
        if sub.shape[0] < h or sub.shape[1] < piece.shape[1]:
            continue
        mm = cv2.matchTemplate(255 - sub, 255 - piece, cv2.TM_CCOEFF_NORMED)
        _, sc, _, (xx, _) = cv2.minMaxLoc(mm)
        if sc > 0.4:
            us.append(a + piece.shape[1] / 2); ds.append(xx - (x + a - lo))
    if len(us) < 3:
        return None
    us, ds = np.array(us), np.array(ds, float)
    keep = np.abs(ds - np.median(ds)) <= max(6.0, 3 * np.median(np.abs(ds - np.median(ds))))
    for _ in range(2):                                 # refit without outliers
        if keep.sum() < 3:
            return None
        b, a0 = np.polyfit(us[keep], ds[keep], 1)
        keep = np.abs(ds - (a0 + b * us)) <= 6
    if abs(b) > 0.02:
        return None
    M = np.float32([[1 + b, 0, x + a0], [0, 1, y]])
    return cv2.warpAffine(draw, M, (Fp.shape[1], Fp.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def near_recall(hyp: str, ref: str) -> float:
    """Secondary measure (search use, not the kill criterion): share of reference
    words of 4+ characters that appear in the OCR within one edit."""
    ref_w = [w for w in words(ref).elements() if len(w) >= 4]
    hyp_w = list(words(hyp))
    if not ref_w or not hyp_w:
        return 0.0
    hit = sum(process.extractOne(w, hyp_w, scorer=Levenshtein.distance, score_cutoff=1) is not None
              for w in ref_w)
    return hit / len(ref_w)


_PADDLE = {}


def ocr_paddle(gray: np.ndarray) -> str:
    """PP-OCRv5: run the Serbian Cyrillic and Latin recognisers and keep, per
    page, the reading with more confident text."""
    from paddleocr import PaddleOCR
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    best, best_c = "", -1.0
    for lang in ("rs_cyrillic", "rs_latin"):
        if lang not in _PADDLE:
            _PADDLE[lang] = PaddleOCR(lang=lang, use_doc_orientation_classify=False,
                                      use_doc_unwarping=False, use_textline_orientation=False)
        res = _PADDLE[lang].predict(rgb)[0]
        texts, scores, boxes = res["rec_texts"], res["rec_scores"], res["rec_boxes"]
        # reading order: top to bottom by line, then left to right
        order = sorted(range(len(texts)), key=lambda i: (round(boxes[i][1] / 25), boxes[i][0]))
        c = float(np.sum([scores[i] * len(texts[i]) for i in order]))
        if c > best_c:
            best_c, best = c, "\n".join(normalize_script(texts[i]) for i in order)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="data/shred_sr_train_a")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="model2_readable_page/out_kill")
    ap.add_argument("--engines", default="tesseract", help="comma list: tesseract,paddle")
    ap.add_argument("--save_images", action="store_true")
    ap.add_argument("--variants", default="clean,compose_ink,compose,anchored,oracle,oracle_lift,oracle_ink")
    a = ap.parse_args()
    ds, out = ROOT / a.set, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    gt = json.loads((ds / "ground_truth.json").read_text())
    params = json.loads((ds / "generator_params.json").read_text())
    pdf_of = {Path(p).stem: ROOT / p for p in params["pdfs"]}
    pages = sorted(k for k, p in gt["pages"].items() if p["text"].strip() and "#" not in k
                   and None not in p["strip_ids"] and len(p["strip_ids"]) > 20)
    random.Random(a.seed).shuffle(pages)
    known = {"tesseract": ocr, "paddle": ocr_paddle}
    engines = {e: known[e] for e in a.engines.split(",")}
    tag = "_".join(engines)
    rows = []
    for page_id in pages[:a.n]:
        pg = gt["pages"][page_id]
        doc_id, pi = page_id.rsplit("/p", 1)
        with pymupdf.open(pdf_of[doc_id]) as doc:
            pix = doc[int(pi)].get_pixmap(dpi=params["dpi"], colorspace=pymupdf.csGRAY)
            clean = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
        inkmap, inkfull, cropped, full, lifted, ytops = [], [], [], [], [], []
        for pid in pg["strip_ids"]:
            p = extract(cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1], pid)
            if gt["pieces"][pid]["flipped"]:
                p = rotated(p)
            inkmap.append(paper_gray(p)); cropped.append(crop_gray(p, 4)); full.append(full_gray(p))
            lifted.append(full_gray(p, 4))
            inkfull.append((255 - 255 * np.clip(p.ink, 0, 1)).astype(np.uint8))
            ytops.append(gt["pieces"][pid]["y_top"])
        order = list(range(len(cropped)))
        oracle, placed = compose_oracle(full, ytops, clean)
        variants = {
            "clean": lambda: clean,
            "compose_ink": lambda: compose(inkmap, order, align=12),
            "compose": lambda: compose(cropped, order, align=12),
            "anchored": lambda: compose_anchored(cropped, order),
            "oracle": lambda: oracle,
            "oracle_lift": lambda: compose_oracle(full, ytops, clean, draw=lifted)[0],
            # positions from the luminance registration, pixels from Stage 1's ink map
            # (clean background and edges; loses coloured print, see full_gray)
            "oracle_ink": lambda: compose_oracle(full, ytops, clean, draw=inkfull)[0]}
        imgs = {k: variants[k]() for k in a.variants.split(",")}
        res = {"page": page_id, "n_strips": len(order),
               "oracle_match_median": float(np.median([s for *_, s in placed]))}
        safe = page_id.replace("/", "_")
        for name, im in imgs.items():
            if a.save_images:
                cv2.imwrite(str(out / f"{safe}_{name}.png"), im)
            for eng, fn in engines.items():
                txt = fn(im)
                (out / f"{safe}_{name}_{eng}.txt").write_text(txt)
                res[f"{name}/{eng}"] = score(txt, pg["text"]) | {"near_recall": near_recall(txt, pg["text"])}
        rows.append(res)
        print(page_id, {k: round(v["word_recall"], 3) for k, v in res.items() if isinstance(v, dict)}, flush=True)
        (out / f"kill_test_{tag}.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{len(rows)} pages; word recall / CER (median, mean); pages with recall >= 0.90")
    for key in [k for k in rows[0] if isinstance(rows[0][k], dict)]:
        w = np.array([r[key]["word_recall"] for r in rows]); c = np.array([r[key]["cer"] for r in rows])
        nr = np.array([r[key]["near_recall"] for r in rows])
        print(f"{key:22s} recall {np.median(w):.3f} {w.mean():.3f} | CER {np.median(c):.3f} {c.mean():.3f}"
              f" | >=0.90: {(w >= 0.90).sum()}/{len(w)} | within-1-edit recall {np.median(nr):.3f}")


if __name__ == "__main__":
    main()

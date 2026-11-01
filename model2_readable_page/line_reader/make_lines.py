"""Line images for training a cut-aware recogniser (model2_readable_page/docs/readable_pdf_investigation.md §6.1, pivot).

For each complete page of a simulated shred set (true order and orientation),
the scanned strips are placed by kill_test.compose_oracle (registration to the
clean render, so the result is in the clean page's frame) and each text line
of the source PDF is cut out by its own bounding box. The label is the PDF's
text for that line. Lines are stored at a fixed height, grey, white paper.

Rendering per page (--modes, one picked at random per page for training):
  ink   Stage 1's ink map (piece.ink) at the oracle positions
  lum   luminance (full_gray) at the oracle positions
Placement noise: each strip is shifted lengthwise by N(0, --jitter) px before
compositing, standing in for EdgeNet's shift error (median 2 px, §6.1).
Every line is also cut from the clean render (`clean`) for reference.

The line boxes come from the PDF, so a test on these lines leaves out line
finding; say so when quoting a number from them.

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless --with scipy \
     --with pymupdf python model2_readable_page/line_reader/make_lines.py \
     --set data/shred_sr_train_a --out data/stage2_lines/train_a --jitter 2.5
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from cut_cost import ROOT  # noqa: E402
from kill_test import compose_oracle, full_gray  # noqa: E402
from strip.pieces import extract, rotated  # noqa: E402

LINE_H = 48


def shift_len(im: np.ndarray, d: int) -> np.ndarray:
    """Shift a strip (lengthwise = columns) by d px, white fill."""
    if d == 0:
        return im
    out = np.full_like(im, 255)
    if d > 0:
        out[:, d:] = im[:, :-d]
    else:
        out[:, :d] = im[:, -d:]
    return out


def pdf_lines(page: pymupdf.Page, scale: float) -> list[tuple[str, tuple[int, int, int, int]]]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            if abs(ln["dir"][0] - 1) > 1e-3:
                continue                                   # rotated text: skip
            t = "".join(s["text"] for s in ln["spans"]).strip()
            if len(t) < 2:
                continue
            x0, y0, x1, y1 = (v * scale for v in ln["bbox"])
            out.append((t, (int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1)))))
    return out


def cut_line(im: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    x0, y0, x1, y1 = box
    h = y1 - y0
    if h < 6 or x1 - x0 < 8:
        return None
    py, px = int(0.15 * h) + 2, 6
    H, W = im.shape
    a, b = max(0, y0 - py), min(H, y1 + py)
    c, d = max(0, x0 - px), min(W, x1 + px)
    crop = im[a:b, c:d]
    if crop.size == 0:
        return None
    w = max(8, int(round(crop.shape[1] * LINE_H / crop.shape[0])))
    return cv2.resize(crop, (w, LINE_H), interpolation=cv2.INTER_AREA)


def do_page(job: dict) -> list[dict]:
    ds, out = Path(job["ds"]), Path(job["out"])
    gt_pg, pieces_gt = job["pg"], job["pieces"]
    rng = random.Random(job["seed"])
    doc_id, pi = job["page_id"].rsplit("/p", 1)
    with pymupdf.open(job["pdf"]) as doc:
        page = doc[int(pi)]
        pix = page.get_pixmap(dpi=job["dpi"], colorspace=pymupdf.csGRAY)
        clean = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
        lines = pdf_lines(page, job["dpi"] / 72.0)
    full, ink, ytops = [], [], []
    for pid in gt_pg["strip_ids"]:
        p = extract(cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1], pid)
        if pieces_gt[pid]["flipped"]:
            p = rotated(p)
        full.append(full_gray(p))
        ink.append((255 - 255 * np.clip(p.ink, 0, 1)).astype(np.uint8))
        ytops.append(pieces_gt[pid]["y_top"])
    images = {"clean": clean}
    for mode in job["modes"]:
        src = ink if mode == "ink" else full
        draw = [shift_len(s, int(round(rng.gauss(0, job["jitter"])))) for s in src] if job["jitter"] else src
        images[mode], _ = compose_oracle(full, ytops, clean, draw=draw)
    safe = job["page_id"].replace("/", "_")
    rows = []
    for i, (text, box) in enumerate(lines):
        for name, im in images.items():
            crop = cut_line(im, box)
            if crop is None:
                continue
            f = f"{safe}_{i:03d}_{name}.png"
            cv2.imwrite(str(out / "img" / f), crop)
            rows.append({"file": f, "page": job["page_id"], "line": i, "render": name, "text": text,
                         "box": box})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="pages (0 = all complete pages)")
    ap.add_argument("--modes", default="ink,lum")
    ap.add_argument("--one_mode", action="store_true", help="one random mode per page (training)")
    ap.add_argument("--jitter", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    ds, out = ROOT / a.set, ROOT / a.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    gt = json.loads((ds / "ground_truth.json").read_text())
    params = json.loads((ds / "generator_params.json").read_text())
    pdf_of = {Path(p).stem: str(ROOT / p) for p in params["pdfs"]}
    pages = sorted(k for k, p in gt["pages"].items() if p["text"].strip() and "#" not in k
                   and None not in p["strip_ids"] and len(p["strip_ids"]) > 20)
    random.Random(a.seed).shuffle(pages)
    if a.n:
        pages = pages[:a.n]
    modes = a.modes.split(",")
    jobs = []
    for j, pid in enumerate(pages):
        pg = gt["pages"][pid]
        m = [random.Random(a.seed * 1000 + j).choice(modes)] if a.one_mode else modes
        jobs.append({"ds": str(ds), "out": str(out), "page_id": pid, "pdf": pdf_of[pid.rsplit("/p", 1)[0]],
                     "dpi": params["dpi"], "pg": pg, "pieces": {s: gt["pieces"][s] for s in pg["strip_ids"]},
                     "modes": m, "jitter": a.jitter, "seed": a.seed * 1000 + j})
    rows = []
    with ProcessPoolExecutor(a.workers) as ex, open(out / "labels.jsonl", "w") as fh:
        for k, r in enumerate(ex.map(do_page, jobs)):
            rows += r
            for x in r:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            if k % 20 == 0:
                print(f"{k + 1}/{len(jobs)} pages, {len(rows)} line images", flush=True)
    print(f"done: {len(jobs)} pages, {len(rows)} line images -> {out}")


if __name__ == "__main__":
    main()

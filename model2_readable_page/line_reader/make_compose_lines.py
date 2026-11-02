"""Training lines rendered the way Stage 2 will see them (model2_readable_page/docs/readable_pdf_investigation.md §6.4).

Like make_lines.py, but each page is assembled by textsearch.compose (strips cropped
to their median cut edges and butted together, one lengthwise shift per join, no
stretch correction), as e2e.py does with EdgeNet's shifts. Here the shift of each
join is the true one (from registering both strips to the clean render) plus
N(0, --jitter) px, standing in for EdgeNet's error.

Labels: every PDF line box is painted with its index into a line-id map of the
clean page; each strip's patch of that map (sampled at the strip's registered
position, stretch included) is composed exactly like the strip itself, so a
line's box on the composed page is the bounding box of its id there.

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless --with scipy \
     --with pymupdf --with rapidfuzz python model2_readable_page/line_reader/make_compose_lines.py \
     --set data/shred_sr_train_a --out data/stage2_lines/compose_a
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
from kill_test import compose_oracle, crop_gray, full_gray  # noqa: E402
from make_lines import pdf_lines  # noqa: E402
from strip.pieces import extract, rotated  # noqa: E402
from strip.textsearch import compose, paper_gray  # noqa: E402
from strip.weights import torch_load  # noqa: E402

LINE_H = 48
NONE = 255


def fit_stretch(Fp: np.ndarray, im: np.ndarray, y: int, x: int, seg: int = 250, reach: int = 40):
    """(a0, b): strip column u sits at frame column x + a0 + (1 + b) u (kill_test._refine's fit)."""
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
        return 0.0, 0.0
    us, ds = np.array(us), np.array(ds, float)
    keep = np.abs(ds - np.median(ds)) <= max(6.0, 3 * np.median(np.abs(ds - np.median(ds))))
    b, a0 = 0.0, float(np.median(ds))
    for _ in range(2):
        if keep.sum() < 3:
            return float(np.median(ds)), 0.0
        b, a0 = np.polyfit(us[keep], ds[keep], 1)
        keep = np.abs(ds - (a0 + b * us)) <= 6
    return (float(a0), float(b)) if abs(b) <= 0.02 else (float(np.median(ds)), 0.0)


def do_page(job: dict) -> list[dict]:
    ds, out = Path(job["ds"]), Path(job["out"])
    rng = random.Random(job["seed"])
    doc_id, pi = job["page_id"].rsplit("/p", 1)
    with pymupdf.open(job["pdf"]) as doc:
        page = doc[int(pi)]
        pix = page.get_pixmap(dpi=job["dpi"], colorspace=pymupdf.csGRAY)
        clean = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
        lines = pdf_lines(page, job["dpi"] / 72.0)[:NONE - 1]
    idmap = np.full(clean.shape, NONE, np.uint8)
    for i, (_, (x0, y0, x1, y1)) in enumerate(lines):
        idmap[y0:y1, x0:x1] = i
    pieces, full, ytops = [], [], []
    for pid in job["strip_ids"]:
        p = extract(cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1], pid)
        if job["pieces"][pid]["flipped"]:              # Stage 1 hands over oriented views
            p = rotated(p)
        pieces.append(p); full.append(full_gray(p)); ytops.append(job["pieces"][pid]["y_top"])
    _, placed = compose_oracle(full, ytops, clean)
    pad = 30
    F = np.ascontiguousarray(np.rot90(clean, -1)); IF = np.ascontiguousarray(np.rot90(idmap, -1))
    Fp = np.full((F.shape[0] + 2 * pad, F.shape[1] + 2 * pad), 255, np.uint8); Fp[pad:-pad, pad:-pad] = F
    IFp = np.full_like(Fp, NONE); IFp[pad:-pad, pad:-pad] = IF
    ends, idstrips, scales = [], [], []
    for p, im, (y, x, s) in zip(pieces, full, placed):
        y, x = y + pad, x + pad
        a0, b = fit_stretch(Fp, im, y, x) if s > 0.2 else (0.0, 0.0)
        t, bt = int(np.ceil(np.median(p.top))), int(np.floor(np.median(p.bottom)))
        if bt - t <= 8:
            t, bt = 0, im.shape[0]
        u = np.arange(im.shape[1])
        cols = np.clip(np.round(x + a0 + (1 + b) * u).astype(int), 0, IFp.shape[1] - 1)
        rows = np.clip(np.arange(y + t, y + bt), 0, IFp.shape[0] - 1)
        idstrips.append(np.ascontiguousarray(IFp[np.ix_(rows, cols)]))
        ends.append(x + a0 + (1 + b) * im.shape[1]); scales.append(1 + b)
    if job.get("style") == "a4":
        return a4_rows(job, rng, pieces, idstrips, ends, scales, clean, lines, pad, out)
    order = list(range(len(pieces)))
    jit = [0.0] + [rng.gauss(0, job["jitter"]) for _ in order[1:]]
    shift = {(k, k + 1): int(round(ends[k + 1] - ends[k] + jit[k + 1])) for k in order[:-1]}
    fn = lambda u, v: shift[(u, v)]                                    # noqa: E731
    ids = compose(idstrips, order, shift_fn=fn)
    safe = job["page_id"].replace("/", "_")
    rows_out = []
    for render in job["renders"]:
        strips = [crop_gray(p) if render == "lum" else paper_gray(p) for p in pieces]
        img = compose(strips, order, shift_fn=fn)
        assert img.shape == ids.shape
        for i, (text, _) in enumerate(lines):
            ys, xs = np.nonzero(ids == i)
            if len(ys) < 20:
                continue
            y0, y1 = int(np.percentile(ys, 1)), int(np.percentile(ys, 99)) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            h = y1 - y0
            if h < 6 or x1 - x0 < 8:
                continue
            # crop padding varies, as found-line boxes do
            py0, py1 = int(rng.uniform(0.05, 0.3) * h) + 2, int(rng.uniform(0.05, 0.3) * h) + 2
            px0, px1 = rng.randint(2, 14), rng.randint(2, 14)
            H, W = img.shape
            crop = img[max(0, y0 - py0):min(H, y1 + py1), max(0, x0 - px0):min(W, x1 + px1)]
            w = max(8, int(round(crop.shape[1] * LINE_H / crop.shape[0])))
            crop = cv2.resize(crop, (w, LINE_H), interpolation=cv2.INTER_AREA)
            f = f"{safe}_{i:03d}_c{render}.png"
            cv2.imwrite(str(out / "img" / f), crop)
            rows_out.append({"file": f, "page": job["page_id"], "line": i, "render": "c" + render,
                             "text": text, "w": w})
    return rows_out


_FILL = {}


def a4_rows(job, rng, pieces, idstrips, ends, scales, clean, lines, pad, out) -> list[dict]:
    """Lines as Stage 2 shows them: strips at the true pitch on the page frame, lengthwise
    position and stretch as a4_compose.py fits them (truth + small noise: its residual is a
    median 1.3 px), paper lost at the cuts grey; `a4fill` also runs the gap filler
    (runs/stage2/fill_v2, CPU) over the page."""
    from a4_compose import render
    H, W = clean.shape                                     # page frame = the page (a4_frame snaps to it)
    n = len(pieces)
    pitch = W / n
    strips = [crop_gray(p) for p in pieces]
    # frame column = F column - pad; strip column u sits at ends - (len - u) * scale
    e = np.array(ends, float) - pad + np.array([rng.gauss(0, 1.5) for _ in range(n)])
    s = np.array(scales) + np.array([rng.gauss(0, 0.001) for _ in range(n)])
    img, cover = render(strips, e, s, W, H, pitch, with_cover=True)
    ids = render(idstrips, e, s, W, H, pitch, interp=cv2.INTER_NEAREST, fill=NONE)
    imgs = {"a4": img}
    if "a4fill" in job["renders"]:
        import torch
        torch.set_num_threads(1)
        from fill_train import UNet, fill_page
        if "m" not in _FILL:
            m = UNet(); m.load_state_dict(torch_load(job["fill_model"])); m.eval()
            _FILL["m"] = m
        imgs["a4fill"] = fill_page(_FILL["m"], img, cover, torch.device("cpu"))[0]
    safe = job["page_id"].replace("/", "_")
    rows_out = []
    for render_name, im in imgs.items():
        for i, (text, _) in enumerate(lines):
            ys, xs = np.nonzero(ids == i)
            if len(ys) < 20:
                continue
            y0, y1 = int(np.percentile(ys, 1)), int(np.percentile(ys, 99)) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            h = y1 - y0
            if h < 6 or x1 - x0 < 8:
                continue
            py0, py1 = int(rng.uniform(0.05, 0.3) * h) + 2, int(rng.uniform(0.05, 0.3) * h) + 2
            px0, px1 = rng.randint(2, 14), rng.randint(2, 14)
            crop = im[max(0, y0 - py0):min(H, y1 + py1), max(0, x0 - px0):min(W, x1 + px1)]
            w = max(8, int(round(crop.shape[1] * LINE_H / crop.shape[0])))
            crop = cv2.resize(crop, (w, LINE_H), interpolation=cv2.INTER_AREA)
            f = f"{safe}_{i:03d}_{render_name}.png"
            cv2.imwrite(str(out / "img" / f), crop)
            rows_out.append({"file": f, "page": job["page_id"], "line": i, "render": render_name, "text": text, "w": w})
    return rows_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--renders", default="lum,ink")
    ap.add_argument("--jitter", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--style", default="compose", help="compose (Stage 1 butt-joined) or a4 (Stage 2 page frame)")
    ap.add_argument("--fill_model", default="runs/stage2/fill_v2/fill.pt")
    a = ap.parse_args()
    ds, out = ROOT / a.set, ROOT / a.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    gt = json.loads((ds / "ground_truth.json").read_text())
    params = json.loads((ds / "generator_params.json").read_text())
    pdf_of = {Path(p).stem: str(ROOT / p) for p in params["pdfs"]}
    pages = sorted(k for k, p in gt["pages"].items() if p["text"].strip() and "#" not in k
                   and None not in p["strip_ids"] and len(p["strip_ids"]) > 20)
    if a.n:
        pages = pages[:a.n]
    jobs = [{"ds": str(ds), "out": str(out), "page_id": k, "pdf": pdf_of[k.rsplit("/p", 1)[0]], "dpi": params["dpi"],
             "strip_ids": gt["pages"][k]["strip_ids"],
             "pieces": {s: gt["pieces"][s] for s in gt["pages"][k]["strip_ids"]},
             "renders": a.renders.split(","), "jitter": a.jitter, "seed": a.seed * 1000 + j,
             "style": a.style, "fill_model": str(ROOT / a.fill_model)}
            for j, k in enumerate(pages)]
    n = 0
    with ProcessPoolExecutor(a.workers) as ex, open(out / "labels.jsonl", "w") as fh:
        for k, r in enumerate(ex.map(do_page, jobs)):
            n += len(r)
            for x in r:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            if k % 25 == 0:
                print(f"{k + 1}/{len(jobs)} pages, {n} line images", flush=True)
    print(f"done: {len(jobs)} pages, {n} line images -> {out}")


if __name__ == "__main__":
    main()

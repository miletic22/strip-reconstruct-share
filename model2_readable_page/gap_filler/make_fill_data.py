"""Training pages for the seam/gap filler (model2_readable_page/docs/readable_pdf_investigation.md §2.4, investigator layer).

For each complete page of a simulated shred set, the strips are drawn at their true
positions in the clean page's frame (kill_test.compose_oracle), as a4_compose.py
draws them: luminance cropped to the median cut edges, frayed edge lines lifted,
and paper lost at the cuts left as gaps. Saved per page (PNG, 300 dpi):
  <page>_in.png     the strips; gaps (no paper) at GAP grey
  <page>_cover.png  255 where some strip has paper, 0 in the gaps
  <page>_clean.png  the source page rendered (the target)
The filler learns clean from (in, cover). Only gap pixels and a thin band at each
cut may be changed at use time; see fill_train.py.

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless --with scipy \
     --with pymupdf --with rapidfuzz python model2_readable_page/gap_filler/make_fill_data.py \
     --set data/shred_sr_train_b --out data/stage2_fill/train_b --n 200
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from a4_compose import GAP  # noqa: E402
from cut_cost import ROOT  # noqa: E402
from kill_test import compose_oracle, full_gray  # noqa: E402
from strip.pieces import extract, rotated  # noqa: E402


def is_heldout(page_id: str) -> bool:
    """EdgeNet's validation documents (make_sr_dev.py / make_kill_set.py split): the
    kill-test dev pages come from these, so training must leave them out."""
    doc = page_id.split("/")[0].rsplit("_p", 1)[0]
    return int(hashlib.sha1(doc.encode()).hexdigest(), 16) % 1000 / 1000 < 0.12


def do_page(job: dict) -> str:
    ds, out = Path(job["ds"]), Path(job["out"])
    doc_id, pi = job["page_id"].rsplit("/p", 1)
    with pymupdf.open(job["pdf"]) as doc:
        pix = doc[int(pi)].get_pixmap(dpi=job["dpi"], colorspace=pymupdf.csGRAY)
        clean = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
    full, draw, mask, ytops = [], [], [], []
    for pid in job["strip_ids"]:
        p = extract(cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1], pid)
        if job["pieces"][pid]["flipped"]:
            p = rotated(p)
        g = full_gray(p)
        t, b = int(np.ceil(np.median(p.top))), int(np.floor(np.median(p.bottom)))
        if b - t <= 8:
            t, b = 0, g.shape[0]
        d = np.full_like(g, 255); d[t:b] = full_gray(p, job["lift"])[t:b]
        m = np.full_like(g, 255); m[t:b] = 0
        full.append(g); draw.append(d); mask.append(m); ytops.append(job["pieces"][pid]["y_top"])
    img, placed = compose_oracle(full, ytops, clean, draw=draw)
    gaps, _ = compose_oracle(full, ytops, clean, draw=mask)      # same registration, so same placement
    cover = np.where(gaps < 128, 255, 0).astype(np.uint8)
    img = np.where(cover > 0, img, GAP).astype(np.uint8)
    safe = job["page_id"].replace("/", "_")
    ink_in = (img < 128) & (cover > 0)                           # check: scan ink lies on the target's ink
    near = cv2.dilate((clean < 160).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if (ink_in & near).sum() < job["min_agree"] * max(1, ink_in.sum()):
        return safe + " skipped (strips do not match the render)"
    cv2.imwrite(str(out / f"{safe}_in.png"), img)
    cv2.imwrite(str(out / f"{safe}_cover.png"), cover)
    cv2.imwrite(str(out / f"{safe}_clean.png"), clean)
    return safe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--lift", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min_agree", type=float, default=0.85)
    ap.add_argument("--exclude_heldout", action="store_true", help="leave out the dev documents (training sets)")
    a = ap.parse_args()
    ds, out = ROOT / a.set, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    gt = json.loads((ds / "ground_truth.json").read_text())
    params = json.loads((ds / "generator_params.json").read_text())
    pdf_of = {Path(p).stem: str(ROOT / p) for p in params["pdfs"]}
    pages = sorted(k for k, p in gt["pages"].items() if p["text"].strip() and "#" not in k
                   and None not in p["strip_ids"] and len(p["strip_ids"]) > 20)
    if a.exclude_heldout:
        pages = [k for k in pages if not is_heldout(k)]
    relaid = set(params.get("relaid_out_pages", []))
    pages = [k for k in pages if k not in relaid]               # re-laid out: strips no longer match the PDF render
    random.Random(a.seed).shuffle(pages)
    if a.n:
        pages = pages[:a.n]
    jobs = [{"ds": str(ds), "out": str(out), "page_id": k, "pdf": pdf_of[k.rsplit("/p", 1)[0]], "dpi": params["dpi"],
             "strip_ids": gt["pages"][k]["strip_ids"], "lift": a.lift, "min_agree": a.min_agree,
             "pieces": {s: gt["pieces"][s] for s in gt["pages"][k]["strip_ids"]}} for k in pages]
    with ProcessPoolExecutor(a.workers) as ex:
        for k, s in enumerate(ex.map(do_page, jobs)):
            if k % 25 == 0 or "skipped" in s:
                print(f"{k + 1}/{len(jobs)} {s}", flush=True)
    print(f"done: {len(jobs)} pages -> {out}")


if __name__ == "__main__":
    main()

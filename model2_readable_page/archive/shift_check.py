"""How good is the edge model's lengthwise shift between true neighbours?

Ground truth stores where each strip sits across the page (y_top) but not its
lengthwise offset, so the reference here is registration to the clean render
(kill_test.compose_oracle's template match, translation only). For each pair of
true neighbours (u, v) on a page the reference shift is

    d_true = end_v - end_u     (column of each strip's page-top end, as compose uses)

and it is compared with
    edge     textsearch.edge_shift_fn on the compat `shift` matrix (EdgeNet)
    profile  textsearch._shift, the ink-profile search compose(align=12) uses
    zero     top-aligned (compose with align=0)
Pairs where either strip is blank or registered weakly (score < 0.4) are left
out and counted. Errors are in pixels at the set's dpi; a line pitch is ~50 px.

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless --with scipy \
     --with pymupdf --with rapidfuzz python model2_readable_page/archive/shift_check.py \
     --set runs/deep/sr_dev_4mm --compat runs/compat/sr_dev_4mm.npz --n 15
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
from cut_cost import ROOT  # noqa: E402
from kill_test import full_gray  # noqa: E402
from strip.pieces import extract, rotated  # noqa: E402
from strip.textsearch import _shift, edge_shift_fn, paper_gray  # noqa: E402


def register(im: np.ndarray, yt: float, Fp: np.ndarray, pad: int) -> tuple[int, float]:
    """Column of the strip's page-top end in the frame, and the match score."""
    h, w = im.shape
    r0 = int(max(0, yt + pad - 25))
    region = Fp[r0:r0 + h + 50]
    if (255 - im.astype(np.float32)).sum() < 2e3 or region.shape[0] < h or region.shape[1] < w:
        return 0, 0.0
    m = cv2.matchTemplate(255 - region, 255 - im, cv2.TM_CCOEFF_NORMED)
    _, s, _, (x, _) = cv2.minMaxLoc(m)
    return x + w, float(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="runs/deep/sr_dev_4mm")
    ap.add_argument("--compat", default="runs/compat/sr_dev_4mm.npz")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="model2_readable_page/out_shift/shift_check.json")
    a = ap.parse_args()
    ds = ROOT / a.set
    gt = json.loads((ds / "ground_truth.json").read_text())
    params = json.loads((ds / "generator_params.json").read_text())
    pdf_of = {Path(p).stem: ROOT / p for p in params["pdfs"]}
    z = np.load(ROOT / a.compat, allow_pickle=True)
    idx = {pid: i for i, pid in enumerate(z["ids"])}
    assert not bool(z["flips"]), "flip-aware compat files are not handled here"
    pages = sorted(k for k, p in gt["pages"].items() if p["text"].strip() and "#" not in k
                   and len(p["strip_ids"]) > 20 and all(s in idx for s in p["strip_ids"] if s))
    random.Random(a.seed).shuffle(pages)
    pad, rows, skipped = 30, [], 0
    for page_id in pages[:a.n]:
        pg = gt["pages"][page_id]
        doc_id, pi = page_id.rsplit("/p", 1)
        with pymupdf.open(pdf_of[doc_id]) as doc:
            pix = doc[int(pi)].get_pixmap(dpi=params["dpi"], colorspace=pymupdf.csGRAY)
            clean = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
        F = np.ascontiguousarray(np.rot90(clean, -1))
        Fp = np.full((F.shape[0] + 2 * pad, F.shape[1] + 2 * pad), 255, np.uint8)
        Fp[pad:-pad, pad:-pad] = F
        # Stage 1 sees each piece as stored (compat flips False), so the edge
        # shift refers to stored views; a flipped piece's true neighbour is its
        # 180-degree view, which the shift matrix does not hold.
        ends, scores, stored, flipped = [], [], [], []
        sids = [s for s in pg["strip_ids"] if s]
        # true neighbours only: consecutive in strip_ids with no missing strip between
        adjacent = {k for k in range(len(pg["strip_ids"]) - 1) if pg["strip_ids"][k] and pg["strip_ids"][k + 1]}
        pos = {k: sids.index(pg["strip_ids"][k]) for k in adjacent}
        for pid in sids:
            p = extract(cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1], pid)
            stored.append(paper_gray(p))
            fl = gt["pieces"][pid]["flipped"]
            flipped.append(fl)
            e, s = register(full_gray(rotated(p) if fl else p), gt["pieces"][pid]["y_top"], Fp, pad)
            ends.append(e); scores.append(s)
        gi = [idx[s] for s in sids]
        fn = edge_shift_fn(z["shift"][np.ix_(gi, gi)], stored)
        for k in sorted(pos.values()):
            if min(scores[k], scores[k + 1]) < 0.4 or flipped[k] or flipped[k + 1]:
                skipped += 1
                continue
            d_true = ends[k + 1] - ends[k]
            rows.append({"page": page_id, "k": k, "true": int(d_true), "edge": int(fn(k, k + 1)),
                         "profile": int(_shift(stored[k], stored[k + 1], 12)),
                         "len_u": stored[k].shape[1], "len_v": stored[k + 1].shape[1]})
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    t = np.array([r["true"] for r in rows])
    print(f"{len(rows)} true-neighbour pairs on {min(a.n, len(pages))} pages; {skipped} skipped "
          f"(blank, weak registration or flipped)")
    for name in ("edge", "profile", "zero"):
        p = np.zeros_like(t) if name == "zero" else np.array([r[name] for r in rows])
        for sign in (1, -1):
            e = np.abs(sign * p - t)
            print(f"{name:8s} sign {sign:+d}: MAE {e.mean():6.1f} px | median {np.median(e):5.1f} | "
                  f"within 3 px {np.mean(e <= 3):.2f} | > 25 px (half a line) {np.mean(e > 25):.2f}")
            if name == "zero":
                break


if __name__ == "__main__":
    main()

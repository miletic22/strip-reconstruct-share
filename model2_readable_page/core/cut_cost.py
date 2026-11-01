"""Probe: how much does strip-cutting alone cost Tesseract, before any solver error?

For a few pages of a simulated Serbian set, OCR three images of the same page:
  clean   the source PDF page rendered at the set's dpi (upper bound)
  truth   the page re-composed from its scanned strips in the TRUE order and
          orientation (textsearch.compose, ink-profile alignment); dropped strips
          are simply absent, as Stage 1 would leave them
  anchored  as truth, but each strip aligned to the last few placed strips
          (compose_anchored below), to separate alignment from cut damage
  shuf1   as truth, but with one random adjacent pair of strips swapped (one
          Stage-1 mistake = two wrong joins)
and score each against the PDF text layer (page.get_text, the dataset's ground
truth) by character error rate after whitespace normalisation, plus word recall
(multiset). Reading-order differences between Tesseract and PyMuPDF inflate CER
for all three equally, so read the deltas, not the levels.

Feasibility only: run it on a TRAINING set (default shred_sr_train_a), never on a
held-out test set, so no test numbers are seen before the protocol is fixed.

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless --with scipy \
     --with pymupdf --with rapidfuzz python model2_readable_page/core/cut_cost.py \
     --set data/shred_sr_train_a --n 8 --out model2_readable_page/out
Writes per-page JSON and the composed images (PNG) to --out; do not commit them.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from strip.pieces import extract, rotated  # noqa: E402
from strip.textsearch import compose, paper_gray  # noqa: E402
from strip.ocr import normalize_script  # noqa: E402

TESSDATA = ROOT / "models" / "tessdata"


def compose_anchored(strips: list[np.ndarray], order: list[int], reach: int = 40, k: int = 6) -> np.ndarray:
    """Probe alternative to textsearch.compose: each strip's lengthwise shift is
    matched against the mean ink profile of the last k placed strips (in page
    coordinates), not just its one neighbour, so a single bad pairwise match
    cannot carry a whole-line jump down the rest of the page."""
    imgs = [strips[v] for v in order]
    L = max(im.shape[1] for im in imgs) + 2 * reach
    prof = lambda im: cv2.GaussianBlur((255.0 - im.astype(np.float32)).sum(0)[None], (0, 0), 2.0)[0]
    placed, ends = [], []
    for im in imgs:
        p = prof(im)
        if not placed:
            off = reach + (L - 2 * reach - im.shape[1])
        else:
            ref = np.mean(placed[-k:], axis=0)
            base = ends[-1] - im.shape[1]
            best, off = -np.inf, base
            for s in range(-reach, reach + 1):
                o = base + s
                if o < 0 or o + im.shape[1] > L:
                    continue
                r = ref[o:o + im.shape[1]]
                v = float(np.dot(r - r.mean(), p - p.mean())) / (np.linalg.norm(r - r.mean()) * np.linalg.norm(p - p.mean()) + 1e-6) - 0.002 * abs(s)
                if v > best:
                    best, off = v, o
        off = int(min(max(off, 0), L - im.shape[1]))
        canvas = np.zeros(L, np.float32)
        canvas[off:off + im.shape[1]] = p
        placed.append(canvas)
        ends.append(off + im.shape[1])
    out = np.full((sum(im.shape[0] for im in imgs), L), 255, np.uint8)
    r = 0
    for im, e in zip(imgs, ends):
        out[r:r + im.shape[0], e - im.shape[1]:e] = im
        r += im.shape[0]
    return np.ascontiguousarray(np.rot90(out, 1))


def ocr(gray: np.ndarray, langs: str = "srp+srp_latn+eng", psm: int = 3) -> str:
    ok, png = cv2.imencode(".png", gray)
    out = subprocess.run(["tesseract", "stdin", "stdout", "--psm", str(psm), "-l", langs,
                          "--tessdata-dir", str(TESSDATA)], input=png.tobytes(), capture_output=True)
    return "\n".join(normalize_script(l) for l in out.stdout.decode("utf-8", "replace").splitlines())


def norm(s: str) -> str:
    s = s.replace("­", "").replace("-\n", "")
    return re.sub(r"\s+", " ", s).strip()


def words(s: str) -> Counter:
    return Counter(w.lower() for w in re.findall(r"\w+", s) if len(w) > 1)


def score(hyp: str, ref: str) -> dict:
    h, r = norm(hyp), norm(ref)
    wr, wh = words(ref), words(hyp)
    return {"cer": Levenshtein.distance(h, r) / max(1, len(r)),
            "word_recall": sum((wr & wh).values()) / max(1, sum(wr.values())),
            "word_precision": sum((wr & wh).values()) / max(1, sum(wh.values())),
            "chars_hyp": len(h), "chars_ref": len(r)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="data/shred_sr_train_a")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="model2_readable_page/out")
    ap.add_argument("--align", type=int, default=12)
    a = ap.parse_args()
    ds, out = ROOT / a.set, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    gt = json.loads((ds / "ground_truth.json").read_text())
    params = json.loads((ds / "generator_params.json").read_text())
    pdf_of = {Path(p).stem: ROOT / p for p in params["pdfs"]}
    rng = random.Random(a.seed)
    pages = [k for k, p in gt["pages"].items() if p["text"].strip() and "#" not in k
             and sum(s is not None for s in p["strip_ids"]) > 20]
    rng.shuffle(pages)
    rows = []
    for page_id in pages[:a.n]:
        pg = gt["pages"][page_id]
        doc_id, pi = page_id.rsplit("/p", 1)
        src = pdf_of.get(doc_id)
        if src is None or not src.exists():
            print("no source pdf for", page_id); continue
        with pymupdf.open(src) as doc:
            pix = doc[int(pi)].get_pixmap(dpi=params["dpi"], colorspace=pymupdf.csGRAY)
            clean = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
        ids = [s for s in pg["strip_ids"] if s]
        strips = []
        for pid in ids:
            img = cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1]
            p = extract(img, pid)
            if gt["pieces"][pid]["flipped"]:
                p = rotated(p)
            strips.append(paper_gray(p))
        truth = compose(strips, list(range(len(strips))), align=a.align)
        anch = compose_anchored(strips, list(range(len(strips))))
        order = list(range(len(strips)))
        i = rng.randrange(1, len(order) - 2)
        order[i], order[i + 1] = order[i + 1], order[i]
        shuf = compose(strips, order, align=a.align)
        res = {"page": page_id, "n_strips": len(ids), "n_missing": pg["strip_ids"].count(None)}
        for name, im in (("clean", clean), ("truth", truth), ("anchored", anch), ("shuf1", shuf)):
            txt = ocr(im)
            res[name] = score(txt, pg["text"])
            safe = page_id.replace("/", "_")
            cv2.imwrite(str(out / f"{safe}_{name}.png"), im)
            (out / f"{safe}_{name}.txt").write_text(txt)
        rows.append(res)
        print(json.dumps({k: (v if not isinstance(v, dict) else {m: round(x, 3) for m, x in v.items()})
                          for k, v in res.items()}), flush=True)
    (out / "cut_cost.json").write_text(json.dumps(rows, indent=1))
    for name in ("clean", "truth", "anchored", "shuf1"):
        c = np.array([r[name]["cer"] for r in rows]); w = np.array([r[name]["word_recall"] for r in rows])
        print(f"{name:6s} CER median {np.median(c):.3f} mean {c.mean():.3f} | word recall median {np.median(w):.3f}")


if __name__ == "__main__":
    main()

"""OCR-realistic version of model1_reassembly/single_page/lm_bakeoff.py: does the LM signal survive OCR?

For real lines of Serbian government PDFs (data/sr_gov_pdfs/train text layers and
their own rendering at 300 dpi):
  foreign  replace a strip-width column band (4, 5 or 6 mm) of the line image with
           the same page-x band of a line from another document (what a wrong
           neighbouring strip contributes to every line it crosses)
  swap     swap two adjacent strip-width bands of the same line (two strips swapped)
Each image (original and corrupted) is mildly degraded (blur, noise, JPEG), OCR'd
with Tesseract (--psm 7, srp or srp_latn by the page's script) and scored by LM
fluency per character. Accuracy = share where the original scores higher (ties,
i.e. identical OCR, count as failures and are reported).

The same corruption is applied to the text layer using pymupdf's per-character
boxes (characters whose centre falls in the band), so "clean text" and "OCR"
accuracies are on the same corruptions; the gap is what OCR noise costs.

usage: uv run python model1_reassembly/single_page/lm_ocr_bakeoff.py --n 300 --models jerteh/gpt2-vrabac classla/bcms-bertic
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
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from textsearch_dev import degrade, page_list  # noqa: E402

from strip.ocr import normalize_script  # noqa: E402
from strip.textsearch import tesseract_words  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DPI = 300
S = DPI / 72.0


def page_data(row: dict):
    pdf = ROOT / f"data/sr_gov_pdfs/{row['split']}/{row['file']}"
    with pymupdf.open(pdf) as d:
        page = d[0]
        pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
        lines = []
        for b in page.get_text("rawdict")["blocks"]:
            for ln in b.get("lines", []):
                chars = [(c["c"], c["bbox"]) for sp in ln["spans"] for c in sp["chars"]]
                text = "".join(c for c, _ in chars)
                if sum(c.isalpha() for c in text) < 30:
                    continue
                x0, y0, x1, y1 = ln["bbox"]
                if (x1 - x0) * S < 600 or (y1 - y0) * S > 120:
                    continue
                lines.append({"chars": chars, "bbox": (x0 * S, y0 * S, x1 * S, y1 * S)})
    return gray, lines


def crop(gray, bbox, pad=6):
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    return gray[max(y0 - pad, 0):y1 + pad, max(x0 - 12, 0):x1 + 12].copy(), max(x0 - 12, 0), max(y0 - pad, 0)


def text_in(chars, xa, xb):
    """Characters whose centre (page px) is in [xa, xb)."""
    return [(i, c) for i, (c, bb) in enumerate(chars) if xa <= (bb[0] + bb[2]) / 2 * S < xb]


def make_cases(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    rows = page_list("train", seed=seed)
    cache = {}

    def get(r):
        if r["file"] not in cache:
            cache[r["file"]] = page_data(r)
        return cache[r["file"]]

    cases = []
    tries = 0
    while len(cases) < n and tries < 20 * n:
        tries += 1
        r = rng.choice(rows)
        gray, lines = get(r)
        if not lines:
            continue
        ln = rng.choice(lines)
        mm = rng.choice([4.0, 5.0, 6.0])
        w = int(round(mm / 25.4 * DPI))
        img, ox, oy = crop(gray, ln["bbox"])
        x0, x1 = ln["bbox"][0], ln["bbox"][2]
        kind = "foreign" if len(cases) % 2 == 0 else "swap"
        xa = rng.uniform(x0 + 0.1 * (x1 - x0), x1 - 0.1 * (x1 - x0) - 2 * w)
        xa = int(xa)
        chars = ln["chars"]
        orig_text = "".join(c for c, _ in chars)
        bad = img.copy()
        ca, cb = xa - ox, xa - ox + w
        if kind == "foreign":
            r2 = rng.choice([q for q in rows if q["file"].rsplit("_p", 1)[0] != r["file"].rsplit("_p", 1)[0]
                             and q["script"] == r["script"]])
            g2, l2 = get(r2)
            l2 = [l for l in l2 if l["bbox"][0] < xa and l["bbox"][2] > xa + w]
            if not l2:
                continue
            o = rng.choice(l2)
            oy2 = int(round(o["bbox"][1])) - 6
            h = img.shape[0]
            patch = g2[max(oy2, 0):max(oy2, 0) + h, xa:xa + w]
            if patch.shape != (h, w):
                continue
            bad[:, ca:cb] = patch
            ins = "".join(c for _, c in text_in(o["chars"], xa, xa + w))
            idx = [i for i, _ in text_in(chars, xa, xa + w)]
            if not idx and not ins:
                continue
            if idx:
                bad_text = "".join(c for c, _ in chars[:idx[0]]) + ins + "".join(c for c, _ in chars[idx[-1] + 1:])
            else:
                continue
        else:
            a = img[:, ca:cb].copy()
            b = img[:, cb:cb + w].copy()
            if b.shape[1] != w:
                continue
            bad[:, ca:cb], bad[:, cb:cb + w] = b, a
            ia = [i for i, _ in text_in(chars, xa, xa + w)]
            ib = [i for i, _ in text_in(chars, xa + w, xa + 2 * w)]
            if not ia or not ib:
                continue
            ta = "".join(chars[i][0] for i in ia)
            tb = "".join(chars[i][0] for i in ib)
            bad_text = "".join(c for c, _ in chars[:ia[0]]) + tb + ta + "".join(c for c, _ in chars[ib[-1] + 1:])
        if bad_text == orig_text:
            continue
        cases.append({"page": r["file"], "script": r["script"], "mm": mm, "kind": kind,
                      "orig_text": " ".join(orig_text.split()), "bad_text": " ".join(bad_text.split()),
                      "orig_img": degrade(img, nrng), "bad_img": degrade(bad, nrng)})
    return cases


def ocr_line(img, lang):
    g = cv2.copyMakeBorder(img, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
    ws = tesseract_words(g, lang, psm=7)
    return normalize_script(" ".join(w["text"].strip() for w in ws))


def score(model, texts):
    from strip.lm import DiscriminatorScorer, LineScorer
    if "bertic" in model:
        lm = DiscriminatorScorer(model, batch=32)
        f = lm.fluency(texts)
    else:
        lm = LineScorer(model, batch=32)
        f = lm.fluency(texts)
    del lm
    return np.asarray(f, np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--models", nargs="+", default=["jerteh/gpt2-vrabac", "classla/bcms-bertic"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="runs/textsearch/lm_ocr_bakeoff.json")
    args = ap.parse_args()
    t0 = time.time()
    cases = make_cases(args.n, args.seed)
    print(f"{len(cases)} cases in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    jobs = [(c["orig_img"], "srp" if c["script"] == "cyrillic" else "srp_latn") for c in cases] + \
           [(c["bad_img"], "srp" if c["script"] == "cyrillic" else "srp_latn") for c in cases]
    with ThreadPoolExecutor(args.workers) as ex:
        ocr = list(ex.map(lambda j: ocr_line(*j), jobs))
    n = len(cases)
    for c, a, b in zip(cases, ocr[:n], ocr[n:]):
        c["orig_ocr"], c["bad_ocr"] = a, b
    print(f"OCR {time.time() - t0:.0f}s", flush=True)
    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, c in enumerate(cases[:6]):          # a few example images for the presentation
        img = np.vstack([c["orig_img"], np.full((8, c["orig_img"].shape[1]), 0, np.uint8), c["bad_img"]])
        cv2.imwrite(str(out_dir / f"bakeoff_{k}_{c['kind']}.png"), img)
    summary = {}
    for model in args.models:
        t1 = time.time()
        texts = [c[k] for k in ("orig_text", "bad_text", "orig_ocr", "bad_ocr") for c in cases]
        f = score(model, texts).reshape(4, n)
        sec = time.time() - t1
        for c, a, b, oa, ob in zip(cases, *f):
            c[model] = {"clean": [a, b], "ocr": [oa, ob]}
        res = {"seconds": round(sec, 1)}
        for kind in ("foreign", "swap", "all"):
            for script in ("cyrillic", "latin", "all"):
                sel = [c for c in cases if kind in ("all", c["kind"]) and script in ("all", c["script"])]
                if not sel:
                    continue
                def acc(key):
                    v = [(c[model][key][0], c[model][key][1]) for c in sel]
                    v = [(a, b) for a, b in v if np.isfinite(a) and np.isfinite(b)]
                    return round(sum(a > b for a, b in v) / max(len(v), 1), 3), len(v)
                cl, ncl = acc("clean")
                oc, noc = acc("ocr")
                ties = sum(c["orig_ocr"] == c["bad_ocr"] for c in sel) / len(sel)
                res[f"{kind}/{script}"] = {"clean": cl, "ocr": oc, "n": len(sel), "n_scored_ocr": noc,
                                           "ocr_identical": round(ties, 3)}
        summary[model] = res
        print(model, json.dumps(res, indent=1), flush=True)
    for mm in (4.0, 5.0, 6.0):
        sel = [c for c in cases if c["mm"] == mm]
        summary.setdefault("by_width", {})[mm] = {
            m: round(float(np.mean([c[m]["ocr"][0] > c[m]["ocr"][1] for c in sel])), 3) for m in args.models}
    keep = [{k: v for k, v in c.items() if not k.endswith("_img")} for c in cases]
    Path(args.out).write_text(json.dumps({"summary": summary, "protocol": vars(args), "cases": keep},
                                         indent=1, ensure_ascii=False, default=float))
    print(json.dumps(summary["by_width"]))


if __name__ == "__main__":
    main()

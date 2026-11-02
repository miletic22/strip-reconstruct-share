"""End-to-end text test of the pilot recogniser (model2_readable_page/docs/readable_pdf_investigation.md §6.3).

On the 29 complete kill-test dev pages, in the TRUE order (Stage 1's ordering is
assumed right here; wrong joins are not tested):
  1. place the strips with Stage 1's own lengthwise shifts (EdgeNet compat
     `shift`, textsearch.edge_shift_fn + compose: one shift per join, no
     stretch correction), strips cropped to their median cut edges;
  2. find text lines on the composed page, with no help from the PDF:
       tess  Tesseract's layout analysis (--psm 3, TSV line boxes)
       proj  morphological line finder (find_lines below)
  3. read each line with the CRNN, and for reference with Tesseract --psm 7;
     also Tesseract on the whole page (--psm 3), as in the kill test.
Pages are scored exactly as in kill_test.py / eval_lines.py. Renderings:
ink (Stage 1's ink map) and lum (luminance); `clean` runs the same line finders
and readers on the clean render, the ceiling for line finding.

usage (from repo root; the compat file comes from
  uv run python -m strip.deep.compat runs/stage2/kill_dev runs/stage2/kill_dev_compat.npz \
     --edgenet models/deep/edgenet_s0.pt --calibration models/deep/calibration_s0tta.json):
  uv run --with rapidfuzz python model2_readable_page/core/e2e.py --out model2_readable_page/out_e2e
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import csv
import io
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import torch
from eval_lines import TESSDATA, score, tess_line  # noqa: E402
from train_lines import CRNN, ROOT, Lines, collate, decode  # noqa: E402
from kill_test import crop_gray  # noqa: E402
from strip.weights import torch_load  # noqa: E402
from strip.ocr import normalize_script  # noqa: E402
from strip.pieces import extract  # noqa: E402
from strip.textsearch import compose, edge_shift_fn, paper_gray  # noqa: E402

LINE_H = 48


def tess_page(gray: np.ndarray) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Whole-page Tesseract text and its line boxes (x0, y0, x1, y1)."""
    ok, png = cv2.imencode(".png", gray)
    env = {"OMP_THREAD_LIMIT": "1", "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin"}
    args = ["tesseract", "stdin", "stdout", "--psm", "3", "-l", "srp+srp_latn+eng", "--tessdata-dir", str(TESSDATA)]
    txt = subprocess.run(args, input=png.tobytes(), capture_output=True, env=env).stdout.decode("utf-8", "replace")
    tsv = subprocess.run(args + ["-c", "tessedit_create_tsv=1"], input=png.tobytes(), capture_output=True,
                         env=env).stdout.decode("utf-8", "replace")
    rows = list(csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE))
    boxes = []
    for r in rows:
        if r.get("level") == "4":
            x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
            if 10 <= h <= 200 and w >= 15:
                boxes.append((x, y, x + w, y + h))
    return "\n".join(normalize_script(l) for l in txt.splitlines()), boxes


def find_lines(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Text lines without a layout engine: dark pixels, minus long vertical
    structures (cut edges, rules), smeared sideways so the letters of a line
    join but neighbouring lines and columns do not; components taller than a
    line are split at row-profile minima."""
    ink = (gray < 150).astype(np.uint8)
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 90)))
    ink = ink & (1 - vert)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))       # specks
    smear = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(smear, 8)
    cand = [tuple(st[i, :4]) for i in range(1, n) if st[i, 3] >= 10 and st[i, 2] >= 20 and st[i, 4] >= 80]
    if not cand:
        return []
    med = float(np.median([h for *_, h in cand if h < 120] or [40]))
    boxes = []
    for x, y, w, h in cand:
        if h <= 1.7 * med:
            boxes.append((x, y, x + w, y + h)); continue
        prof = ink[y:y + h, x:x + w].sum(1).astype(np.float32)
        prof = np.convolve(prof, np.ones(5) / 5, "same")
        k = max(1, int(round(h / med)))
        cuts = [0]
        for j in range(1, k):                     # cut near each expected boundary at the lowest row
            c = int(j * h / k); lo, hi = max(1, c - int(0.35 * med)), min(h - 1, c + int(0.35 * med))
            cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else c)
        cuts.append(h)
        for a, b in zip(cuts, cuts[1:]):
            if b - a >= 10:
                boxes.append((x, y + a, x + w, y + b))
    return boxes


def cut(im: np.ndarray, box) -> np.ndarray | None:
    x0, y0, x1, y1 = box
    h = y1 - y0
    py, px = int(0.15 * h) + 2, 6
    H, W = im.shape
    crop = im[max(0, y0 - py):min(H, y1 + py), max(0, x0 - px):min(W, x1 + px)]
    if crop.size == 0 or crop.shape[0] < 6:
        return None
    w = max(8, int(round(crop.shape[1] * LINE_H / crop.shape[0])))
    return cv2.resize(crop, (w, LINE_H), interpolation=cv2.INTER_AREA)


def do_page(job: dict) -> dict:
    ds, out = Path(job["ds"]), Path(job["out"])
    z = np.load(job["compat"])
    idx = {pid: i for i, pid in enumerate(z["ids"])}
    doc_id, pi = job["page_id"].rsplit("/p", 1)
    with pymupdf.open(job["pdf"]) as doc:
        pix = doc[int(pi)].get_pixmap(dpi=job["dpi"], colorspace=pymupdf.csGRAY)
        clean = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
    sids = job["strip_ids"]
    ink, lum = [], []
    for pid in sids:
        p = extract(cv2.imread(str(ds / "pieces" / f"{pid}.jpg"))[..., ::-1], pid)
        ink.append(paper_gray(p)); lum.append(crop_gray(p))
    gi = [idx[s] for s in sids]
    order = list(range(len(sids)))
    fn = edge_shift_fn(z["shift"][np.ix_(gi, gi)], ink)
    pages = {"clean": clean, "ink": compose(ink, order, shift_fn=fn), "lum": compose(lum, order, shift_fn=fn)}
    safe = job["page_id"].replace("/", "_")
    res = {"page": job["page_id"], "lines": []}
    for render, im in pages.items():
        cv2.imwrite(str(out / "pages" / f"{safe}_{render}.png"), im)
        txt, tboxes = tess_page(im)
        res[f"{render}/page/tesseract"] = txt
        for finder, boxes in (("tess", tboxes), ("proj", find_lines(im))):
            boxes = sorted(boxes, key=lambda b: (round(b[1] / 30), b[0]))
            for k, b in enumerate(boxes):
                c = cut(im, b)
                if c is None:
                    continue
                f = f"{safe}_{render}_{finder}_{k:03d}.png"
                cv2.imwrite(str(out / "lines" / f), c)
                res["lines"].append({"file": f, "render": render, "finder": finder, "k": k,
                                     "tess": tess_line(out / "lines" / f) if job["tess_lines"] else ""})
    print(job["page_id"], {r: sum(1 for l in res["lines"] if l["render"] == r) for r in pages}, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="runs/stage2/kill_dev")
    ap.add_argument("--compat", default="runs/stage2/kill_dev_compat.npz")
    ap.add_argument("--model", default="runs/stage2/rec_pilot/model.pt")
    ap.add_argument("--out", default="model2_readable_page/out_e2e")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--no_tess_lines", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    ds, out = ROOT / a.set, ROOT / a.out
    (out / "pages").mkdir(parents=True, exist_ok=True); (out / "lines").mkdir(exist_ok=True)
    gt = json.loads((ds / "ground_truth.json").read_text())
    params = json.loads((ds / "generator_params.json").read_text())
    pdf_of = {Path(p).stem: str(ROOT / p) for p in params["pdfs"]}
    pages = sorted(k for k, p in gt["pages"].items() if p["text"].strip() and "#" not in k
                   and None not in p["strip_ids"] and len(p["strip_ids"]) > 20)
    if a.n:
        pages = pages[:a.n]
    assert not any(gt["pieces"][s]["flipped"] for k in pages for s in gt["pages"][k]["strip_ids"])
    jobs = [{"ds": str(ds), "out": str(out), "compat": str(ROOT / a.compat), "page_id": k,
             "pdf": pdf_of[k.rsplit("/p", 1)[0]], "dpi": params["dpi"], "strip_ids": gt["pages"][k]["strip_ids"],
             "tess_lines": not a.no_tess_lines} for k in pages]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(do_page, jobs))

    ck = torch_load(ROOT / a.model)
    cs = ck["charset"]
    model = CRNN(len(cs) + 1); model.load_state_dict(ck["model"]); model.eval()
    allines = [l for r in results for l in r["lines"]]
    items = [(out / "lines" / l["file"], "") for l in allines]
    dl = torch.utils.data.DataLoader(Lines(items, cs, False), batch_size=48, collate_fn=collate)
    with torch.no_grad():
        for X, _, ws, ids in dl:
            for i, h in zip(ids, decode(model(X).log_softmax(-1), [w // 4 for w in ws], cs)):
                allines[i]["crnn"] = normalize_script(h)

    scores = {}
    for r in results:
        ref = gt["pages"][r["page"]]["text"]
        for render in ("clean", "ink", "lum"):
            scores.setdefault(f"{render}/page/tesseract", []).append(score(r[f"{render}/page/tesseract"], ref))
            for finder in ("tess", "proj"):
                ls = sorted((l for l in r["lines"] if l["render"] == render and l["finder"] == finder),
                            key=lambda l: l["k"])
                for eng in ("crnn",) + (() if a.no_tess_lines else ("tess",)):
                    txt = "\n".join(l[eng] for l in ls)
                    name = "tesseract" if eng == "tess" else eng
                    scores.setdefault(f"{render}/lines:{finder}/{name}", []).append(score(txt, ref))
    (out / "e2e_lines.json").write_text(json.dumps(results, ensure_ascii=False))
    summary = {}
    print("\npages; word recall median (mean) | CER median | pages >= 0.90 | within-1-edit median")
    for k, v in sorted(scores.items()):
        w = np.array([x["word_recall"] for x in v]); c = np.array([x["cer"] for x in v])
        n = np.array([x["near_recall"] for x in v])
        summary[k] = {"n": len(v), "recall_median": float(np.median(w)), "recall_mean": float(w.mean()),
                      "cer_median": float(np.median(c)), "pages_ge_090": int((w >= 0.9).sum()),
                      "near_median": float(np.median(n))}
        print(f"{k:32s} {len(v):3d}  {np.median(w):.3f} ({w.mean():.3f}) | {np.median(c):.3f} | "
              f"{(w >= 0.9).sum()}/{len(w)} | {np.median(n):.3f}")
    (out / "e2e_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

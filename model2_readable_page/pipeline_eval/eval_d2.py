"""Readability of Stage 2 page images on REAL shreds (D2 = S-ISRI-OCR, 20 pages, English).

For each D2 page, Tesseract (eng, --psm 3) reads each page image variant in
--dir (a4_compose.py output, plus fill_apply.py output when present), and the
reading is scored against the page's ISRI ground-truth text (match_isri.py
mapping): set recall of words of 3+ letters, as in §3.5, and multiset recall.
An independent reader (Tesseract never saw these images in training) standing in
for a human reader; blind human transcription is the stronger check.

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless python model2_readable_page/pipeline_eval/eval_d2.py \
      --dir model2_readable_page/out_a4_d2 --fill model2_readable_page/out_fill_d2
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def words(s: str) -> Counter:
    return Counter(w.lower() for w in re.findall(r"[A-Za-z]{3,}", s))


def ocr(path: Path) -> str:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    ok, png = cv2.imencode(".png", im)
    return subprocess.run(["tesseract", "stdin", "stdout", "--psm", "3", "-l", "eng"], input=png.tobytes(),
                          capture_output=True, env={"OMP_THREAD_LIMIT": "1", "PATH": "/opt/homebrew/bin:/usr/bin"}
                          ).stdout.decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="model2_readable_page/out_a4_d2")
    ap.add_argument("--fill", default="model2_readable_page/out_fill_d2")
    ap.add_argument("--match", default="model2_readable_page/out_isri/match.json")
    ap.add_argument("--out", default="model2_readable_page/out_a4_d2/eval_d2.json")
    a = ap.parse_args()
    match = json.loads((ROOT / a.match).read_text())
    variants = {"compose (today)": "{d}/{p}_p0_compose.png", "A4 frame + fit": "{d}/{p}_p0_a4_fit.png",
                "A4 + filler": "{f}/{p}_p0_filled_grey.png"}
    jobs = []
    for p, m in sorted(match.items()):
        for v, pat in variants.items():
            f = ROOT / pat.format(d=a.dir, f=a.fill, p=p)
            if f.exists():
                jobs.append((p, v, f))
    with ThreadPoolExecutor(10) as ex:
        texts = list(ex.map(lambda j: ocr(j[2]), jobs))
    res = {}
    for (p, v, _), t in zip(jobs, texts):
        ref = words((ROOT / match[p]["gt_file"]).read_text(errors="replace"))
        hyp = words(t)
        res.setdefault(v, []).append({"page": p, "set_recall": len(set(ref) & set(hyp)) / max(1, len(set(ref))),
                                      "recall": sum((ref & hyp).values()) / max(1, sum(ref.values()))})
    print("variant              pages  set recall median (mean)  word recall median (mean)")
    for v, rows in res.items():
        s = np.array([r["set_recall"] for r in rows]); w = np.array([r["recall"] for r in rows])
        print(f"{v:20s} {len(rows):5d}  {np.median(s):.3f} ({s.mean():.3f})            {np.median(w):.3f} ({w.mean():.3f})")
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

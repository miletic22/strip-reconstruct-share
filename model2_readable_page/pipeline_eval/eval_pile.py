"""Whole-pile readability of Stage 2 page images (Stage 1 -> Stage 2 back to back).

Reads every page image in --pages (fill_apply.py *_filled_grey.png, or a4_compose.py
*_a4_fit.png) with the leak-free CRNN on lines found on the page (e2e.find_lines),
pools all text, and scores it against all ground-truth page texts of the pile as one
bag of words. Pooling makes split pages (fragments) and wrongly merged pages
comparable with whole pages: a word counts wherever it is read.

usage (from repo root):
  uv run --with rapidfuzz python model2_readable_page/pipeline_eval/eval_pile.py --pages model2_readable_page/out_fill_mixed
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from e2e import cut, find_lines  # noqa: E402
from train_lines import CRNN, ROOT, Lines, collate, decode  # noqa: E402
from strip.ocr import normalize_script  # noqa: E402
from strip.weights import torch_load  # noqa: E402


def words(s: str) -> Counter:
    return Counter(w.lower() for w in re.findall(r"\w+", s) if len(w) > 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--glob", default="*_filled_grey.png")
    ap.add_argument("--set", default="runs/stage2/kill_dev")
    ap.add_argument("--model", default="runs/stage2/rec_noleak/model.pt")
    a = ap.parse_args()
    gt = json.loads((ROOT / a.set / "ground_truth.json").read_text())["pages"]
    ref = Counter()
    for k, v in gt.items():
        if "#" not in k and v["text"].strip() and len(v["strip_ids"]) > 20:
            ref += words(v["text"])
    ck = torch_load(ROOT / a.model)
    cs = ck["charset"]
    m = CRNN(len(cs) + 1); m.load_state_dict(ck["model"]); m.eval()
    tmp = ROOT / a.pages / "_lines"
    tmp.mkdir(exist_ok=True)
    items, n_pages = [], 0
    for f in sorted(glob.glob(str(ROOT / a.pages / a.glob))):
        im = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        n_pages += 1
        for k, b in enumerate(sorted(find_lines(im), key=lambda b: (round(b[1] / 30), b[0]))):
            c = cut(im, b)
            if c is not None:
                p = tmp / f"{Path(f).stem}_{k:03d}.png"
                cv2.imwrite(str(p), c)
                items.append((p, ""))
    hyp = Counter()
    dl = torch.utils.data.DataLoader(Lines(items, cs, False), batch_size=48, collate_fn=collate)
    with torch.no_grad():
        for X, _, ws, _ in dl:
            for h in decode(m(X).log_softmax(-1), [w // 4 for w in ws], cs):
                hyp += words(normalize_script(h))
    hit = sum((ref & hyp).values())
    ref4 = [w for w in ref if len(w) >= 4]
    hw = list(hyp)
    near = sum(process.extractOne(w, hw, scorer=Levenshtein.distance, score_cutoff=1) is not None for w in ref4)
    print(f"{a.pages}: {n_pages} page images, {len(items)} lines | pile word recall {hit / sum(ref.values()):.3f} "
          f"| precision {hit / max(1, sum(hyp.values())):.3f} | distinct 4+ letter words within 1 edit "
          f"{near / max(1, len(ref4)):.3f}")


if __name__ == "__main__":
    main()

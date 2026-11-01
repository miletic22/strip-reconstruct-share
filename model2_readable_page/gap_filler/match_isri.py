"""Match each D2 (S-ISRI-OCR) shredded page to its ISRI ground-truth text.

Pastes the raw D2 strips side by side in file order (true order), masks the
background white, OCRs the page with Tesseract (eng), and picks the ISRI
page whose ground-truth word set overlaps most. Writes
model2_readable_page/out_isri/match.json. Data stays under data/ (gitignored).

    uv run python model2_readable_page/gap_filler/match_isri.py
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D2 = os.path.join(ROOT, "data/external/ufes_paixao/raw/datasets/D2")
ISRI = os.path.join(ROOT, "data/external/isri_ocrtk/x")
OUT = os.path.join(ROOT, "model2_readable_page/out_isri")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]{3,}", text.lower())


def compose(doc: str) -> Image.Image:
    strips = sorted(glob.glob(os.path.join(D2, "mechanical", doc, "strips", "*.jpeg")))
    cols = []
    for f in strips:
        im = np.asarray(Image.open(f).convert("L")).copy()
        m = os.path.join(D2, "mechanical", doc, "masks", os.path.basename(f)[:-5] + ".npy")
        if os.path.exists(m):
            mask = np.load(m).astype(bool)
            if mask.shape == im.shape:
                # Pack each row's paper pixels to the left, so neighbouring
                # strips meet along their edges instead of across a gap.
                w = int(np.median(mask.sum(1)[mask.sum(1) > 0]))
                packed = np.full((im.shape[0], w), 255, np.uint8)
                for y in range(im.shape[0]):
                    row = im[y][mask[y]][:w]
                    packed[y, :len(row)] = row
                im = packed
        cols.append(im)
    h = max(c.shape[0] for c in cols)
    cols = [np.pad(c, ((0, h - c.shape[0]), (0, 0)), constant_values=255) for c in cols]
    return Image.fromarray(np.hstack(cols))


def ocr(path: str) -> str:
    r = subprocess.run(["tesseract", path, "-", "-l", "eng", "--psm", "3"],
                       capture_output=True, text=True, check=True)
    return r.stdout


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    names = dict(l.split(" - ") for l in open(os.path.join(D2, "description.txt")).read().split("\n") if " - " in l)
    # One ground-truth text per ISRI page id; the 2B/3A/3B/4B scans share it.
    gt: dict[str, tuple[str, set[str]]] = {}
    for t in glob.glob(os.path.join(ISRI, "*", "*", "*.txt")):
        pid = os.path.basename(t).split(".")[0]
        if pid not in gt:
            txt = open(t, encoding="latin-1").read()
            gt[pid] = (t, set(words(txt)))
    print(f"{len(gt)} ISRI pages with text", file=sys.stderr)

    res = {}
    for doc in sorted(names):
        img = os.path.join(OUT, f"{doc}.png")
        compose(doc).save(img)
        hyp = set(words(ocr(img)))
        scored = sorted(((len(hyp & w) / max(1, len(w)), pid) for pid, (_, w) in gt.items()), reverse=True)
        (s1, p1), (s2, p2) = scored[0], scored[1]
        res[doc] = {"paixao_name": names[doc].strip(), "isri_page": p1, "recall": round(s1, 3),
                    "runner_up": p2, "runner_up_recall": round(s2, 3), "gt_file": os.path.relpath(gt[p1][0], ROOT)}
        print(doc, res[doc], file=sys.stderr)
    json.dump(res, open(os.path.join(OUT, "match.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

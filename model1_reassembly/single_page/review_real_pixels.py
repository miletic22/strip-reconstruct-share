"""Review check: what do the real benchmark strips look like at pixel level,
compared with the simulator's test sets? The shredder was calibrated against
D3 (realism AUC 1.0 in runs/calibrate_shredder.json, top features: grey level
next to the edge, paper colour). If D2/D3 pieces were cleaned upstream (UFES
masks, saturated white paper) the realism target is the preprocessing, not
the paper. Per dataset, 40 random pieces: share of paper pixels that are
exactly saturated (all channels >= 250), paper grey-level sd, piece height.
Output: runs/review/real_pixels.json

    uv run python model1_reassembly/single_page/review_real_pixels.py
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SETS = ["s_marques", "s_isri_ocr", "s_cdip", "runs/deep/sr_test_4mm", "runs/deep/sr_test_5.8mm"]


def main():
    res = {}
    for s in SETS:
        d = ROOT / (s if s.startswith("runs") else f"data/{s}")
        files = sorted((d / "pieces").glob("*.jpg"))
        random.Random(0).shuffle(files)
        sat, sd, h = [], [], []
        for f in files[:40]:
            img = cv2.imread(str(f)).astype(np.int32)
            b, g, r = img[..., 0], img[..., 1], img[..., 2]
            paper = ~(b - r > 40) & (img.mean(2) > 170)
            if paper.sum() < 100:
                continue
            px = img[paper]
            sat.append(float((px.min(1) >= 250).mean()))
            sd.append(float(px.mean(1).std()))
            colsum = (~(b - r > 40)).sum(0)
            h.append(float(np.median(colsum[colsum > 0])) / 300 * 25.4)
        res[s] = {"pieces": len(sat), "saturated_paper_share": round(float(np.median(sat)), 3),
                  "paper_grey_sd": round(float(np.median(sd)), 2), "piece_width_mm": round(float(np.median(h)), 2)}
        print(s, res[s], flush=True)
    (ROOT / "runs/review/real_pixels.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

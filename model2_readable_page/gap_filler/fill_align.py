"""Align each filler target (the PDF render) to its strips: <page>_target.png.

make_fill_data.py places each strip by its lengthwise stretch and shift only; strip
skew and small across-the-page offsets remain, so the PDF render sits 1-10+ px off
the scanned strokes and a network trained on it learns to blur. A smooth dense
optical flow (DIS on blurred images, then smoothed with sigma 8 px) from the
strips to the render moves the render onto the strips. On 6 dev pages it cut the
share of target ink with no scan ink under it, deep inside the strips, from
0.11-0.48 to 0.02-0.18.

usage: uv run --no-project --with numpy --with opencv-python-headless python \
          model2_readable_page/gap_filler/fill_align.py data/stage2_fill/train data/stage2_fill/dev
"""
import glob
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np


def align(base: str) -> str:
    i = cv2.imread(base + "_in.png", 0); c = cv2.imread(base + "_cover.png", 0); t = cv2.imread(base + "_clean.png", 0)
    a = np.where(c > 0, i, 255).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(cv2.GaussianBlur(a, (0, 0), 1.5), cv2.GaussianBlur(t, (0, 0), 1.5), None)   # a(x) ~ t(x + f)
    f = cv2.GaussianBlur(f, (0, 0), 8)
    H, W = t.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cv2.imwrite(base + "_target.png", cv2.remap(t, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderValue=255))
    return base


if __name__ == "__main__":
    bases = [f[:-len("_in.png")] for d in sys.argv[1:] for f in sorted(glob.glob(d + "/*_in.png"))]
    with ProcessPoolExecutor(10) as ex:
        for k, b in enumerate(ex.map(align, bases)):
            if k % 50 == 0:
                print(k + 1, len(bases), flush=True)
    print("done", len(bases))

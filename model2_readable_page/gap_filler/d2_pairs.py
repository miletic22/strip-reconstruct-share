"""Real-damage filler pairs: D2's real shredded strips (Stage 2 A4 page) against the
original ISRI page scan, for checking and adapting the gap filler on real cuts.

Per D2 page: the a4_compose.py output (`*_a4_fit.png`, `*_a4_cover.png`, from
`a4_compose.py --set data/s_isri_ocr --all`) and the matched ISRI page (match_isri.py;
the 300 dpi bilevel `.3A.tif`). The ISRI page is registered onto the A4 page by an
affine ECC fit at quarter resolution (started from the best template-matched scale
and offset), then by the smoothed dense optical flow of fill_align.py. Pages whose
ink agreement stays under --min_agree are dropped. Writes make_fill_data.py-style
files to --out: <page>_in.png, _cover.png, _clean.png (registered original), _target.png.

usage (from repo root):
  uv run --no-project --with numpy --with opencv-python-headless --with pillow \
      python model2_readable_page/gap_filler/d2_pairs.py --out data/stage2_fill/d2
"""
import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def isri_image(page: str) -> np.ndarray:
    f = glob.glob(str(ROOT / f"data/external/isri_ocrtk/x/*.3A/*/{page}.3A.tif"))[0]
    return (np.array(Image.open(f).convert("L")) > 127).astype(np.uint8) * 255


def register(src: np.ndarray, dst: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """Warp src (original) onto dst (A4 strips page)."""
    q = 0.25
    s_ = cv2.resize(255 - src, None, fx=q, fy=q, interpolation=cv2.INTER_AREA).astype(np.float32)
    d_ = cv2.resize(255 - np.where(cover > 0, dst, 255), None, fx=q, fy=q, interpolation=cv2.INTER_AREA).astype(np.float32)
    s_, d_ = cv2.GaussianBlur(s_, (0, 0), 2), cv2.GaussianBlur(d_, (0, 0), 2)
    best = (-1, None)
    for sc in np.linspace(0.85, 1.15, 31):                     # coarse scale + offset by template matching
        t = cv2.resize(s_, None, fx=sc, fy=sc)
        if t.shape[0] > d_.shape[0] + 200 or t.shape[1] > d_.shape[1] + 200:
            continue
        pad = 120
        big = cv2.copyMakeBorder(d_, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        if t.shape[0] > big.shape[0] or t.shape[1] > big.shape[1]:
            continue
        m = cv2.matchTemplate(big, t, cv2.TM_CCOEFF_NORMED)
        _, v, _, (x, y) = cv2.minMaxLoc(m)
        if v > best[0]:
            best = (v, (sc, x - pad, y - pad))
    sc, x, y = best[1]
    W = np.float32([[sc, 0, x], [0, sc, y]])
    try:
        _, W = cv2.findTransformECC(d_, s_, W, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        pass
    W[:, 2] /= q
    warped = cv2.warpAffine(src, W, (dst.shape[1], dst.shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)
    a = np.where(cover > 0, dst, 255).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(cv2.GaussianBlur(a, (0, 0), 1.5), cv2.GaussianBlur(warped, (0, 0), 1.5), None)
    f = cv2.GaussianBlur(f, (0, 0), 8)
    H, Wd = dst.shape
    gx, gy = np.meshgrid(np.arange(Wd, dtype=np.float32), np.arange(H, dtype=np.float32))
    return warped, cv2.remap(warped, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderValue=255)


def agree(img, cover, tgt) -> float:
    ii = (img < 128) & (cover > 0)
    near = cv2.dilate((tgt < 160).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float((ii & near).sum() / max(1, ii.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a4", default="model2_readable_page/out_a4_d2")
    ap.add_argument("--match", default="model2_readable_page/out_isri/match.json")
    ap.add_argument("--out", default="data/stage2_fill/d2")
    ap.add_argument("--min_agree", type=float, default=0.8)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    match = json.loads((ROOT / a.match).read_text())
    for d, m in sorted(match.items()):
        img = cv2.imread(str(ROOT / a.a4 / f"{d}_p0_a4_fit.png"), 0)
        cover = cv2.imread(str(ROOT / a.a4 / f"{d}_p0_a4_cover.png"), 0)
        src = isri_image(m["isri_page"])
        clean, tgt = register(src, img, cover)
        ag = agree(img, cover, tgt)
        keep = ag >= a.min_agree
        print(f"{d} ({m['isri_page']}): ink agreement {ag:.3f}{'' if keep else '  dropped'}", flush=True)
        if keep:
            cv2.imwrite(str(out / f"{d}_in.png"), img); cv2.imwrite(str(out / f"{d}_cover.png"), cover)
            cv2.imwrite(str(out / f"{d}_clean.png"), clean); cv2.imwrite(str(out / f"{d}_target.png"), tgt)


if __name__ == "__main__":
    main()

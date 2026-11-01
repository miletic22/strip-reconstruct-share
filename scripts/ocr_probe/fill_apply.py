"""Apply the seam/gap filler to a4_compose.py pages; added ink is drawn in red.

usage (from repo root):
  uv run python scripts/ocr_probe/fill_apply.py --model runs/stage2/fill_pilot/fill.pt \
      --pages scripts/ocr_probe/out_a4 --out scripts/ocr_probe/out_fill
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fill_train import ROOT, UNet, fill_page, paint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/stage2/fill_pilot/fill.pt")
    ap.add_argument("--pages", default="scripts/ocr_probe/out_a4")
    ap.add_argument("--out", default="scripts/ocr_probe/out_fill")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = UNet(); model.load_state_dict(torch.load(ROOT / a.model, map_location="cpu")); model.to(dev).eval()
    for f in sorted(glob.glob(str(ROOT / a.pages / "*_a4_fit.png"))):
        img = cv2.imread(f, 0); cover = cv2.imread(f.replace("_a4_fit", "_a4_cover"), 0)
        filled, zone = fill_page(model, img, cover, dev)
        stem = Path(f).name.replace("_a4_fit.png", "")
        cv2.imwrite(str(out / f"{stem}_filled_red.png"), paint(img, filled, zone))
        cv2.imwrite(str(out / f"{stem}_filled_grey.png"), filled)
        print(stem, flush=True)


if __name__ == "__main__":
    main()

"""Contact sheet: pieces of a few pages stacked in ground-truth order, pages side by side.

    python -m strip.datasets.peek data/<name> runs/peek_<name>.jpg [--pages 3]

Pieces flagged as flipped in the ground truth are rotated back so a correct dataset
shows upright, readable pages. A red line marks each join; a gap row marks a missing piece.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..contract import GroundTruth, load_manifest


def page_image(dataset: Path, gt: GroundTruth, page_id: str, files: dict[str, str], width: int) -> np.ndarray:
    rows = []
    for pid in gt.pages[page_id].strip_ids:
        if pid is None:
            rows.append(np.full((12, width, 3), (0, 200, 255), np.uint8))
            continue
        im = cv2.imread(str(dataset / files[pid]))
        if gt.pieces[pid].flipped:
            im = cv2.rotate(im, cv2.ROTATE_180)
        s = width / im.shape[1]
        rows.append(cv2.resize(im, (width, max(1, round(im.shape[0] * s))), interpolation=cv2.INTER_AREA))
        rows.append(np.full((2, width, 3), (0, 0, 255), np.uint8))
    return np.vstack(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pages", type=int, default=3)
    ap.add_argument("--width", type=int, default=700)
    args = ap.parse_args()
    gt = GroundTruth.load(args.dataset / "ground_truth.json")
    files = {p["id"]: p["file"] for p in load_manifest(args.dataset)["pieces"]}
    page_ids = list(gt.pages)
    pick = [page_ids[round(i * (len(page_ids) - 1) / max(1, args.pages - 1))] for i in range(min(args.pages, len(page_ids)))]
    imgs = [page_image(args.dataset, gt, p, files, args.width) for p in dict.fromkeys(pick)]
    h = max(i.shape[0] for i in imgs)
    imgs = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in imgs]
    sheet = np.hstack(imgs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(imgs)} pages ({', '.join(dict.fromkeys(pick))}) -> {args.out}")


if __name__ == "__main__":
    main()

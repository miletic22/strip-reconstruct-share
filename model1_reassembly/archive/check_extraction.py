"""Diagnostics: how well does piece extraction recover orientation and edges?"""
import sys
import time

import numpy as np

from strip.contract import GroundTruth, load_manifest
from strip.pieces import load_dataset


def main(ds: str) -> None:
    t = time.time()
    ps = load_dataset(ds, load_manifest(ds))
    print(f"{len(ps)} pieces in {time.time() - t:.1f}s")
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    right = np.array([p.flipped == gt.pieces[p.id].flipped for p in ps])
    has_text = np.array([len(p.lines) > 0 for p in ps])
    print(f"orientation accuracy: all {right.mean():.3f}, pieces with text {right[has_text].mean():.3f} "
          f"(n={has_text.sum()}), blank {right[~has_text].mean() if (~has_text).any() else float('nan'):.3f}")
    print("widths:", np.unique([p.width for p in ps]))
    first = [p.top_roughness for p in ps if gt.pieces[p.id].strip_index == 0 and p.flipped == gt.pieces[p.id].flipped]
    cut = [p.top_roughness for p in ps if gt.pieces[p.id].strip_index > 0 and p.flipped == gt.pieces[p.id].flipped]
    print(f"top-edge roughness: page edge {np.mean(first):.2f}px, cut edge {np.mean(cut):.2f}px")


if __name__ == "__main__":
    main(sys.argv[1])

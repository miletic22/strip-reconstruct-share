"""Cut-edge statistics of real and simulated shreds: the targets for the simulator's tear line.

    uv run python model1_reassembly/physical_tests/contour_stats.py <name>=<dataset> [...] [--out runs/physical/contour_stats.json]

Per set, from strip.physical features (raw paper contours of every piece):
  rms_s     per-edge rms (px) of the contour minus its Gaussian smoothing at sigma s
  corr_s    true neighbours: best correlation over |shift| <= 32 px of the two edges of one
            cut, high-passed at sigma s (strip.physical.contour_corr; unit-norm signals)
  null_s    the same for the true successor's place taken by a random strip of the set
  top1_s    whole-set row argmax of the contour correlation alone (sigma s)
Real sets: D3 = data/s_cdip, D2 = data/s_isri_ocr (300 dpi scans of mechanical strip shreds).
These are the only numbers the simulator's tear line is tuned to; no sideways result is."""
import argparse
import json
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth
from strip.physical import contour_corr, contour_rms, extract_features, highpass, positives

SIGMAS = (4, 16, 64)


def stats(ds: Path, cache: Path | None) -> dict:
    f = extract_features(ds, cache)
    ids = [str(x) for x in f["ids"]]
    gt = GroundTruth.load(ds / "ground_truth.json")
    I, J = positives(gt, ids, False)
    rng = np.random.default_rng(0)
    out = {"strips": len(ids), "true_pairs": int(len(I))}
    for s in SIGMAS:
        rb, rt = contour_rms(f["bottom"], s), contour_rms(f["top"], s)
        out[f"rms_{s}"] = round(float(np.median(np.concatenate([rb[rb > 0], rt[rt > 0]]))), 3)
        C = contour_corr(highpass(f["bottom"], s), highpass(f["top"], s), [32])[32]
        np.fill_diagonal(C, -1)
        out[f"corr_{s}"] = round(float(np.mean(C[I, J])), 4)
        out[f"null_{s}"] = round(float(np.mean(C[I, rng.integers(len(ids), size=len(I))])), 4)
        out[f"top1_{s}"] = round(float(np.mean(C[I].argmax(1) == J)), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="name=dataset_dir")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = {}
    for item in a.sets:
        name, ds = item.split("=", 1)
        cache = Path("runs/physical/cache") / f"{name}.npz"
        res[name] = stats(Path(ds), cache)
        print(name, json.dumps(res[name]), flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

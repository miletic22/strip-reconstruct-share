"""Cut-contour channel for sideways sets (strip.physical channel 1), fitted on train2 only.

    uv run python model1_reassembly/sideways_feed/sideways_contour.py        # fit on train2, write dev2
    uv run python model1_reassembly/sideways_feed/sideways_contour.py C      # after the freeze

Fit: runs/deep/sr_train_sideways_v2 (training-side documents, edge-calibrated simulator);
sigma and shift window chosen there by whole-set top-1 of the true successor among
sigma {16, 32, 64} x window {16, 32}; then the logistic of strip.physical.fit_contour.
Writes runs/sideways/<set>/contour.npz (R = contour llr, ids) for dev2 and C, and the
calibration to models/sideways/contour_cal.json."""
import json
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth
from strip.physical import contour_llr, contour_matrix, extract_features, fit_contour, positives

TRAIN = Path("runs/deep/sr_train_sideways_v2")
SETS = {"dev2": Path("runs/deep/sr_dev_sideways_v2"), "C": Path("runs/deep/sr_testC_sideways_v2"),
        "C_s06": Path("runs/deep/sr_testC_sideways_s06")}


def feats(ds: Path) -> dict:
    return extract_features(ds, Path("runs/physical/cache") / f"{ds.name}.npz")


def main() -> None:
    import sys
    only = sys.argv[1:] or ["dev2"]            # test C only after the freeze: sideways_contour.py C
    cal_path = Path("models/sideways/contour_cal.json")
    if set(only) <= {"C", "C_s06"}:                # test sets: the frozen calibration
        cal = json.loads(cal_path.read_text())
        write(cal, only)
        return
    f = feats(TRAIN)
    ids = [str(x) for x in f["ids"]]
    I, J = positives(GroundTruth.load(TRAIN / "ground_truth.json"), ids, False)
    best = None
    for sigma in (16, 32, 64):
        for window in (16, 32):
            C, ok = contour_matrix(f, sigma, window)
            C = np.where(ok, C, -1)
            np.fill_diagonal(C, -1)
            top1 = float(np.mean(C[I].argmax(1) == J))
            print(f"sigma {sigma} window {window}: train2 top1 {top1:.4f}", flush=True)
            if best is None or top1 > best[0]:
                best = (top1, sigma, window)
    _, sigma, window = best
    cal = fit_contour(f, I, J, False, sigma, window)
    cal["fit_set"] = str(TRAIN)
    cal["train_top1"] = best[0]
    Path("runs/sideways").mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps(cal, indent=1))
    write(cal, only)


def write(cal: dict, names: list[str]) -> None:
    for name in names:
        ds = SETS[name]
        g = feats(ds)
        llr = contour_llr(g, cal, False)
        out = Path("runs/sideways") / name / "contour.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, ids=g["ids"], R=llr.astype(np.float32))
        print(f"{name}: contour llr for {len(g['ids'])} strips -> {out}", flush=True)


if __name__ == "__main__":
    main()

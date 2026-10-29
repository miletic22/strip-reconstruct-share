"""Shared paths and loaders for the physical-evidence experiments (runs/physical)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/physical"
CACHE = OUT / "cache"
CALIB_S0 = ROOT / "runs/deep/s0tta/calibration.json"

# name -> (dataset, baseline compat (raw = recalibrate with CALIB_S0), role)
SETS = {
    "s_cdip": ("data/s_cdip", "runs/deep/s0tta/s_cdip_raw.npz", "dev"),
    "s_isri_ocr": ("data/s_isri_ocr", "runs/deep/s0tta/s_isri_ocr_raw.npz", "test"),
    "s_marques": ("data/s_marques", "runs/deep/s0tta/s_marques_raw.npz", "test"),
    "sr_dev_duplex": ("runs/duplex/sr_dev_duplex", "runs/physical/compat/sr_dev_duplex_front_raw.npz", "dev"),
    "sr_dev_4mm": ("runs/deep/sr_dev_4mm", "runs/physical/compat/sr_dev_4mm_raw.npz", "dev"),
    "sr_test_4mm": ("runs/deep/sr_test_4mm", "runs/deep/s0tta/sr_test_4mm_raw.npz", "test"),
    "sr_full_front": ("runs/duplex/sr_full_4mm_duplex", "runs/duplex/full_front.npz", "test"),
    "sr_full_duplex": ("runs/duplex/sr_full_4mm_duplex", "runs/duplex/full_duplex.npz", "test"),
    "shred_sr_dev_damaged": ("data/shred_sr_dev_damaged", "runs/compat/shred_sr_dev_damaged_v1_lr.npz", "dev"),
    "shred_sr_test": ("data/shred_sr_test", "runs/compat/shred_sr_test.npz", "test"),
    "shred_sr_test_damaged": ("data/shred_sr_test_damaged", "runs/compat/shred_sr_test_damaged.npz", "test"),
}


def feats(name: str) -> dict:
    from strip.physical import extract_features
    ds = ROOT / SETS[name][0]
    return extract_features(ds, CACHE / f"{Path(SETS[name][0]).name}.npz")


def baseline(name: str) -> dict:
    """Baseline EdgeNet compat: *_raw.npz files recalibrated with the s0tta calibration."""
    path = ROOT / SETS[name][1]
    z = dict(np.load(path))
    if path.stem.endswith("_raw"):
        from strip.deep.compat import edge_llr, logit
        cal = json.loads(CALIB_S0.read_text())["edge"]
        S = z["S_edge"].astype(np.float64)
        llr = edge_llr(S, cal, bool(z["flips"])).astype(np.float64)
        np.fill_diagonal(llr, -1e4)
        z["llr"] = llr.astype(np.float32)
        z["L"] = (llr + logit(1.0 / max(len(S) - 1, 2))).astype(np.float32)
    return z

"""Which way was each strip fed: normal (cuts across the text lines) or sideways (cuts along them)?

Normal feed: text lines cross the strip, so ink along the strip comes in short segments that
repeat at the line pitch, and every row across the strip looks alike. Sideways: the strip holds
a slice of one or two lines along its whole length, so ink runs on with word gaps, there is no
line-pitch repeat, and the rows across the strip differ (x-height band, ascenders, gaps).

Features per strip (FEATURES), from the whole strip's ink:
  per     strongest autocorrelation of the ink profile along the strip at lags 35-95 px
          (line pitches of 8-14 pt type at 300 dpi)
  per_lo  the same at lags 8-30 px (letter spacing; strong along a sideways strip)
  cov     share of positions along the strip with ink
  runs    mean length of inked runs along the strip, px (short in normal feed: one line's height)
  rows    variation of ink across the strip, coefficient of variation of the row means
  full    share of inked positions where ink fills more than half the strip height
  length  the strip's length, px (A4 at 300 dpi: about 3508 normal, 2480 sideways)
Blank strips (under 200 dark pixels) get NaN: there is nothing to detect.

A pile is decided from the strips' mean log-odds and the share of strips called sideways.

    uv run python -m strip.feed fit       # training-side sets only -> models/feed_detector.joblib
    uv run python -m strip.feed eval      # dev + test sets -> runs/sideways/feed_detector_v2.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np

from .weights import joblib_load

FEATURES = ["per", "per_lo", "cov", "runs", "rows", "full", "length"]
MODEL = Path("models/feed_detector.joblib")
TRAIN = {"runs/deep/sr_train_normal_v2": 0, "runs/deep/sr_train_sideways_v2": 1}
DEV = {"runs/deep/sr_dev_4mm": 0, "runs/deep/sr_dev_sideways": 1, "runs/deep/sr_dev_sideways_v2": 1}
TEST = {"runs/deep/sr_test_4mm": 0, "runs/deep/sr_test_4mm_sideways": 1, "runs/deep/sr_testB_sideways": 1,
        "runs/deep/sr_testC_sideways_v2": 1, "data/sr_pile10k": 0, "data/sr_pile_sideways": 1}
MIXED = (0.05, 0.95)        # a pile with a sideways share between these is routed strip by strip


def features(p) -> np.ndarray:
    ink = p.ink_any
    out = np.full(len(FEATURES), np.nan)
    out[6] = ink.shape[1]
    if (ink > 0.5).sum() < 200:
        return out
    prof = ink.mean(0).astype(np.float64)
    x = prof - prof.mean()
    W = len(x)
    f = np.fft.rfft(x, 2 * W)
    ac = np.fft.irfft(f * np.conj(f))[:W] / (x @ x + 1e-9)
    on = prof > 0.02
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    runs = edges[1::2] - edges[::2]
    rows = ink.mean(1)
    colfrac = (ink > 0.3).mean(0)
    out[:6] = [ac[35:96].max(), ac[8:31].max(), on.mean(), runs.mean() if len(runs) else 0,
               rows.std() / (rows.mean() + 1e-6), (colfrac > 0.5).mean() / ((colfrac > 0).mean() + 1e-6)]
    return out


def dataset_features(ds: Path, workers: int = 8):
    from .contract import load_manifest
    from .pieces import load_dataset
    pieces = load_dataset(ds, load_manifest(ds), workers=workers)
    with ProcessPoolExecutor(workers) as ex:
        F = np.stack(list(ex.map(features, pieces, chunksize=64)))
    return [p.id for p in pieces], F


def strip_logodds(F: np.ndarray, model=None, use_length: bool = True) -> np.ndarray:
    """Log-odds that each strip was fed sideways; NaN for blank strips."""
    m = model or joblib_load(MODEL)
    clf = m["with_length"] if use_length else m["without_length"]
    cols = slice(None) if use_length else slice(0, 6)
    out = np.full(len(F), np.nan)
    ok = np.isfinite(F[:, :6]).all(1)
    if ok.any():
        p = np.clip(clf.predict_proba(F[ok][:, cols])[:, 1], 1e-4, 1 - 1e-4)
        out[ok] = np.log(p / (1 - p))
    return out


def pile_decision(logodds: np.ndarray) -> dict:
    """'normal', 'sideways' or 'mixed' (route strip by strip), with the evidence."""
    lo = logodds[np.isfinite(logodds)]
    share = float((lo > 0).mean()) if len(lo) else 0.0
    kind = "mixed" if MIXED[0] < share < MIXED[1] else ("sideways" if share >= MIXED[1] else "normal")
    return {"feed": kind, "sideways_share": share, "mean_logodds": float(lo.mean()) if len(lo) else 0.0,
            "inked_strips": int(len(lo))}


def _cache(ds: str):
    c = Path("runs/sideways/feed_cache") / (Path(ds).name + ".npz")
    if c.exists():
        z = np.load(c)
        return [str(i) for i in z["ids"]], z["F"]
    ids, F = dataset_features(Path(ds))
    c.parent.mkdir(parents=True, exist_ok=True)
    np.savez(c, ids=np.array(ids), F=F)
    return ids, F


def fit() -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = [], []
    for ds, v in TRAIN.items():
        _, F = _cache(ds)
        X.append(F)
        y.append(np.full(len(F), v))
    X, y = np.concatenate(X), np.concatenate(y)
    ok = np.isfinite(X[:, :6]).all(1)
    mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    m = {"with_length": mk().fit(X[ok], y[ok]), "without_length": mk().fit(X[ok][:, :6], y[ok]),
         "features": FEATURES, "train_sets": list(TRAIN)}
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, MODEL)
    return m


def evaluate() -> dict:
    m = joblib_load(MODEL)
    res = {"model": str(MODEL), "sets": {}}
    for ds, v in {**TRAIN, **DEV, **TEST}.items():
        _, F = _cache(ds)
        role = "train" if ds in TRAIN else ("dev" if ds in DEV else "test")
        row = {"truth": "sideways" if v else "normal", "role": role}
        for use in (True, False):
            lo = strip_logodds(F, m, use)
            ok = np.isfinite(lo)
            key = "with_length" if use else "without_length"
            row[key] = {"strip_accuracy": round(float(((lo[ok] > 0) == bool(v)).mean()), 4),
                        **pile_decision(lo)}
        row["inked_strips"] = row["with_length"].pop("inked_strips")
        row["without_length"].pop("inked_strips")
        res["sets"][ds] = row
    out = Path("runs/sideways/feed_detector_v2.json")
    out.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "fit":
        fit()
        print("saved", MODEL)
    else:
        print(json.dumps(evaluate(), indent=1))

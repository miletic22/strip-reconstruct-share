"""Was a strip fed sideways? (model1_reassembly/docs/sideways_protocol.md: detector accuracy >= 99%.)

Normal feed: text lines cross the strip, so ink along the strip comes in segments
repeating at the line pitch. Sideways: the strip holds a slice of a line along its
whole length, so ink runs continuously with word gaps and no line-pitch repeat.
Features from both edge bands (strip.deep.bands, as the edge model reads them):
  per  strongest autocorrelation of the ink profile along the strip at lags 35-95 px
       (line pitches of 8-14 pt type at 300 dpi)
  cov  share of positions along the strip with ink in the band
  rows variation of ink across the strip (text-line bands run along a sideways strip)
  full share of inked positions where ink fills more than half the band height
  dirn ink transitions along the strip over transitions across it
Gradient boosting on the dev sets only (normal: runs/deep/sr_dev_4mm; sideways:
runs/deep/sr_dev_sideways); blank strips are left out (no ink, no feed to detect).
A pile decision is the mean strip log-odds.

    uv run python model1_reassembly/sideways_feed/feed_detector.py   # -> runs/sideways/feed_detector.json"""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from strip.contract import load_manifest
from strip.deep.compat import view_bands
from strip.pieces import load_dataset

DEV = {"runs/deep/sr_dev_4mm": 0, "runs/deep/sr_dev_sideways": 1}
TEST = {"runs/deep/sr_test_4mm": 0, "runs/deep/sr_test_4mm_sideways": 1, "runs/deep/sr_testB_sideways": 1}


def features(ds: str) -> np.ndarray:
    pieces = load_dataset(Path(ds), load_manifest(Path(ds)), workers=8)
    top, bot, width = view_bands(pieces)
    out = []
    for i in range(len(pieces)):
        w = int(width[i])
        b = np.concatenate([top[i, 3:, :w], bot[i, 3:, :w]]).astype(np.float32) / 255
        prof = b.mean(0)
        if prof.sum() < 2:                                 # blank strip
            out.append([np.nan] * 5)
            continue
        x = prof - prof.mean()
        ac = np.correlate(x, x, "full")[w - 1:] / (x @ x + 1e-9)
        rows = b.mean(1)                                   # structure across the strip
        ink = b > 0.3
        # vertical runs: in normal feed strokes cross the band in every row of a text-line band
        colfrac = ink.mean(0)
        out.append([float(ac[35:96].max()), float((prof > 0.02).mean()),
                    float(rows.std() / (rows.mean() + 1e-6)), float((colfrac > 0.5).mean() / ((colfrac > 0).mean() + 1e-6)),
                    float(np.abs(np.diff(ink.astype(np.int8), axis=1)).mean() / (np.abs(np.diff(ink.astype(np.int8), axis=0)).mean() + 1e-6))])
    return np.array(out)


def main() -> None:
    F = {ds: features(ds) for ds in list(DEV) + list(TEST)}
    X = np.concatenate([F[d] for d in DEV]); y = np.concatenate([np.full(len(F[d]), v) for d, v in DEV.items()])
    ok = np.isfinite(X).all(1)
    lr = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X[ok], y[ok])
    res = {"model": "HistGradientBoostingClassifier(max_iter=300, lr=0.05)", "sets": {}}
    for ds, v in {**DEV, **TEST}.items():
        x = F[ds]; m = np.isfinite(x).all(1)
        p = np.clip(lr.predict_proba(x[m])[:, 1], 1e-4, 1 - 1e-4)
        logit = np.log(p / (1 - p))
        res["sets"][ds] = {"truth": "sideways" if v else "normal", "strips": int(m.sum()),
                           "strip_accuracy": round(float(((logit > 0) == bool(v)).mean()), 4),
                           "pile_decision": "sideways" if logit.mean() > 0 else "normal",
                           "role": "dev" if ds in DEV else "test"}
    Path("runs/sideways").mkdir(parents=True, exist_ok=True)
    Path("runs/sideways/feed_detector.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

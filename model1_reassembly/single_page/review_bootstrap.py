"""Review check: single-page TSP accuracy of a compatibility matrix on D1/D2 with
per-page values, a page-level bootstrap 95% CI, the share of perfect pages,
and a one-sample comparison with the published means (the per-page published
values are not in the repo, so only the published mean is a reference; a
paired test needs Paixao et al.'s per-page outputs from deeprec-pr20).

    uv run --with elkai python model1_reassembly/single_page/review_bootstrap.py s_isri_ocr runs/compat/s_isri_ocr.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth
from strip.global_solve import Compat, Settings, single_page_eval

ROOT = Path(__file__).resolve().parents[2]
PUB = {"s_marques": {"CVPR20": 93.14, "SIB18": 96.78}, "s_isri_ocr": {"CVPR20": 95.39, "SIB18": 94.78}}


def main(ds, compat):
    z = np.load(ROOT / compat, allow_pickle=True)
    ids, L = [str(x) for x in z["ids"]], z["L"].astype(np.float64)
    gt = GroundTruth.load(ROOT / f"data/{ds}/ground_truth.json")
    r = single_page_eval(gt, ids, Compat.from_dense(np.where(np.isfinite(L), L, -1e4), False),
                         Settings(method="tsp", time_limit=5.0))
    acc = np.array(list(r["per_page"].values())) * 100
    rng = np.random.default_rng(0)
    boots = np.array([rng.choice(acc, len(acc)).mean() for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out = {"dataset": ds, "compat": compat, "n_pages": len(acc), "mean": round(acc.mean(), 2),
           "sd": round(acc.std(), 2), "ci95_bootstrap_pages": [round(lo, 2), round(hi, 2)],
           "median": round(float(np.median(acc)), 2), "worst5": sorted(acc.round(1).tolist())[:5],
           "perfect_pages": round(float((acc == 100).mean()), 3),
           "published_means": PUB.get(ds, {}),
           "share_of_bootstrap_means_above": {k: round(float((boots > v).mean()), 3) for k, v in PUB.get(ds, {}).items()},
           "per_page": {k: round(v * 100, 2) for k, v in r["per_page"].items()}}
    name = Path(compat).stem
    (ROOT / f"runs/review/bootstrap_{ds}_{Path(compat).parent.name}_{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_page"}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Serbian 4 mm test results without the near-duplicate test pages (protocol: report
all 59 pages and the 52 without near-duplicates).

    uv run python model1_reassembly/solver_studies/near_dup_subset.py [out.json]

The near-duplicates are the protocol's: test pages whose character 5-gram Jaccard
overlap with some training page is at least 0.5 (runs/review/leakage.json,
worst_test_pages). Single-page accuracy
is recomputed with the headline compat file (runs/compat/sr_test_4mm.npz, seed 0
without test-time augmentation, as in bench_learned), TSP, each page alone, upright."""
import json
import sys
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth
from strip.global_solve import Compat, Settings, single_page_eval

THRESHOLD = 0.5


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/global_solve/near_dup_subset.json")
    leak = json.loads(Path("runs/review/leakage.json").read_text())["worst_test_pages"]
    overlap = {e["file"].removesuffix(".pdf"): e["max_jaccard"] for e in leak}
    dups = sorted(k for k, v in overlap.items() if v >= THRESHOLD)

    z = np.load("runs/compat/sr_test_4mm.npz")
    ids = [str(x) for x in z["ids"]]
    L = np.where(np.isfinite(z["L"]), z["L"], -1e4).astype(np.float64)
    gt = GroundTruth.load(Path("runs/deep/sr_test_4mm/ground_truth.json"))
    r = single_page_eval(gt, ids, Compat.from_dense(L, bool(z["flips"])), Settings(method="tsp", time_limit=5.0))
    per = {k.split("/")[0]: float(v) for k, v in r["per_page"].items()}
    keep = [p for p in per if p not in dups]
    res = {"near_duplicates": dups, "overlap": {k: round(v, 3) for k, v in sorted(overlap.items(), key=lambda kv: -kv[1])[:10]},
           "all": {"pages": len(per), "mean": round(100 * float(np.mean(list(per.values()))), 2)},
           "without_near_duplicates": {"pages": len(keep), "mean": round(100 * float(np.mean([per[p] for p in keep])), 2)},
           "near_duplicates_only": {"pages": len(per) - len(keep),
                                    "mean": round(100 * float(np.mean([v for p, v in per.items() if p not in keep])), 2)}}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

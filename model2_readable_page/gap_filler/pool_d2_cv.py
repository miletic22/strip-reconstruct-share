"""Pool the 5-fold real-shred (D2) filler results over all 19 pages, with 95% bootstrap
intervals over pages (seed 0, 5,000 resamples).

    uv run python model2_readable_page/gap_filler/pool_d2_cv.py [model2_readable_page/results/d2/fill_cv_d2.log]

The log is what fill_cv_d2.sh printed: per fold, one fill_eval.py JSON line for the
adapted filler, then one for the simulation-only filler (v2), each with per-page counts.
Writes fill_cv_d2_pooled.json next to the log."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    log = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "model2_readable_page/results/d2/fill_cv_d2.log"
    rows = [json.loads(l) for l in open(log) if l.startswith("{")]
    res = {"source": log.name, "bootstrap": "over pages, seed 0, 5000 resamples"}
    for name, sel in [("simulation only (v2)", rows[1::2]), ("+ real pages of the other folds", rows[0::2])]:
        pages = {}
        for r in sel:
            pages.update(r["per_page"])
        ks, rng = sorted(pages), random.Random(0)

        def pool(ks, k):
            return sum(pages[p][k][0] for p in ks) / sum(pages[p][k][1] for p in ks)

        out = []
        res[name] = {"pages": len(ks)}
        for k, field in (("P", "red_ink_precision"), ("R", "lost_ink_recall")):
            bs = sorted(pool([rng.choice(ks) for _ in ks], k) for _ in range(5000))
            res[name][field] = {"value": pool(ks, k), "ci95": [bs[125], bs[4875]]}
            out.append(f"{pool(ks, k):.3f} ({bs[125]:.3f}-{bs[4875]:.3f})")
        print(f"{name}: {len(ks)} pages | red ink that is real ink {out[0]} | lost ink restored {out[1]}")
    (log.parent / "fill_cv_d2_pooled.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()

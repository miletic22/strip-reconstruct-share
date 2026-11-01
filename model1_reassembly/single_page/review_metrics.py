"""Review check: what do the project's metrics actually measure?

1. Orientation: a page reconstructed with every join right but the whole page
   turned 180 degrees (reversed order, every piece flipped) is the same set of
   physical contacts. Does evaluate.neighbor_accuracy (documented as the
   lenient, orientation-free literature metric) give it credit?
2. Page-boundary leniency: how much of the literature metric's denominator is
   "last strip of a page -> first strip of any page" on D1-D3, i.e. free
   credit for a multi-page solution that gets every page boundary "right"
   by construction? (k - 1) / (n - 1).
3. A degenerate multi-page solution: every page perfect except one wrong join
   per page, vs strict neighbour accuracy.
Output: runs/review/metrics.json

    uv run python model1_reassembly/single_page/review_metrics.py
"""
import json
from pathlib import Path

from strip.benchmark import page_instances
from strip.contract import GroundTruth, PageTruth, PieceTruth, Solution
from strip.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[2]


def toy(n=6, flipped=False):
    pieces, ids = {}, [f"s{k}" for k in range(n)]
    for k, p in enumerate(ids):
        pieces[p] = PieceTruth(p, "d", "d/p0", k, n, flipped, 0, 0, 0, "text", "text", 0.1)
    return GroundTruth(1, pieces, {"d/p0": PageTruth("d/p0", "d", "", 1, 1, ids)}), ids


def main():
    res = {}
    gt, ids = toy()
    upright = evaluate(gt, Solution([ids]))
    upside = evaluate(gt, Solution([ids[::-1]], flipped=list(ids)))
    res["orientation"] = {
        "perfect_upright": {k: upright[k] for k in ("neighbor_accuracy", "strict_neighbor_acc", "flip_accuracy", "literature_accuracy")},
        "perfect_but_page_turned_180": {k: upside[k] for k in ("neighbor_accuracy", "strict_neighbor_acc", "flip_accuracy", "literature_accuracy")},
    }
    lin = {}
    for ds in ("s_marques", "s_isri_ocr", "s_cdip"):
        g = GroundTruth.load(ROOT / f"data/{ds}/ground_truth.json")
        pages = page_instances(g)
        n = sum(len(v) for v in pages.values())
        k = len(pages)
        # oracle pages, but inside every page the last two strips swapped (one local error per page)
        chains = [v[:-2] + [v[-1], v[-2]] if len(v) > 2 else v for v in pages.values()]
        r = evaluate(g, Solution(chains), {p for v in pages.values() for p in v} | set(g.pieces))
        lin[ds] = {"n_strips": n, "pages": k, "free_boundary_share": round((k - 1) / (n - 1), 4),
                   "one_swap_per_page": {"literature": round(r["literature_accuracy"], 4),
                                         "neighbor": round(r["neighbor_accuracy"], 4),
                                         "perfect_pages": r["perfect_page_rate"]}}
    res["page_boundary_leniency"] = lin
    out = ROOT / "runs/review/metrics.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

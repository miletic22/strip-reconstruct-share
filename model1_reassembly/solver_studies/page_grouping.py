"""Mixed piles with page grouping by page signatures (solve_pages): learned
compatibility, TSP with a data-driven break (15th percentile of best scores),
fragments grouped into pages by the ink-profile signature, each page ordered by
one TSP. min_sim is chosen on D3 (development) and applied unchanged to D1, D2
and the Serbian test sets (simulated shreds). Page width: Serbian A4 = 2480 px
at 300 dpi; D1-D3: the median page extent of the set."""
import json, os, sys
import numpy as np
from strip.contract import GroundTruth
from strip.evaluate import evaluate
from strip.global_solve import Settings, global_solve, solve_pages

SETS = {"s_cdip": "data/s_cdip", "s_marques": "data/s_marques", "s_isri_ocr": "data/s_isri_ocr",
        "sr_test_4mm": "runs/deep/sr_test_4mm", "sr_test_5.8mm": "runs/deep/sr_test_5.8mm"}

def run(name, min_sims):
    z = np.load(f"{os.environ.get('COMPAT_DIR', 'runs/compat')}/{name}.npz"); ids = [str(x) for x in z["ids"]]; L = z["L"]
    sg = np.load(f"runs/global_solve/sig_{name}.npz"); pos = {str(p): k for k, p in enumerate(sg["ids"])}
    o = np.array([pos[p] for p in ids]); S, W = sg["S"][o], sg["width"][o]
    gt = GroundTruth.load(f"{SETS[name]}/ground_truth.json")
    page_w = 2480.0 if name.startswith("sr_") else float(np.median([p.height_px for p in gt.pages.values()]))
    best = np.max(np.where(np.isfinite(L), L, -1e9), 1); brk = float(np.percentile(best, 15))
    s = Settings(method="tsp", break_logodds=brk, time_limit=30)
    rows = []
    ev = evaluate(gt, global_solve(ids, L, False, s))
    rows.append(dict(name=name, variant="no grouping", min_sim=None, page_ari=ev["page_ari"], nb=ev["neighbor_accuracy"],
                     perfect=ev["perfect_page_rate"], lit=ev["literature_accuracy"], chains_per_page=ev["mean_chains_per_page"]))
    print(json.dumps(rows[-1]), flush=True)
    for ms in min_sims:
        sol = solve_pages(ids, L, S, s, W, page_w, ms)
        ev = evaluate(gt, sol)
        rows.append(dict(name=name, variant="signature grouping", min_sim=ms, page_ari=ev["page_ari"], nb=ev["neighbor_accuracy"],
                         perfect=ev["perfect_page_rate"], lit=ev["literature_accuracy"], chains_per_page=ev["mean_chains_per_page"],
                         chains=len(sol.chains), pages=ev["n_pages"]))
        print(json.dumps(rows[-1]), flush=True)
    return rows

if __name__ == "__main__":
    rows = run("s_cdip", [0.1, 0.2, 0.3, 0.4])
    best = max([r for r in rows if r["min_sim"] is not None], key=lambda r: r["page_ari"])["min_sim"]
    for name in ["s_marques", "s_isri_ocr", "sr_test_4mm", "sr_test_5.8mm"]:
        if os.path.exists(f"{os.environ.get('COMPAT_DIR', 'runs/compat')}/{name}.npz"):   # r2: COMPAT_DIR=runs/compat_r2
            rows += run(name, [best])
    json.dump(rows, open(f"runs/global_solve/page_grouping{os.environ.get('RESULT_TAG', '')}.json", "w"), indent=1)

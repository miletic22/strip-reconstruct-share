"""Phase 1's own page grouping (global_solve.solve_pages, text-line signatures) on a set,
written as a Stage 2 page solution, and compared with assemble_pages.py.

Signatures as model1_reassembly/solver_studies/page_signatures.py (computed here, saved under
runs/stage2/), break at the 15th percentile of best scores and min_sim 0.4, as Phase 1
ran its large pile. Scores both solutions with strip.evaluate and with the inked-strip
measures of assemble_pages.py.

usage: uv run python model2_readable_page/pipeline_eval/phase1_pages.py --set runs/stage2/kill_dev \
          --compat runs/stage2/kill_dev_compat.npz --mine runs/stage2/kill_dev_pages.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth, load_manifest
from strip.evaluate import evaluate
from strip.global_solve import Settings, solve_pages
from strip.pieces import load_dataset

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ps", ROOT / "model1_reassembly/solver_studies/page_signatures.py")
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="runs/stage2/kill_dev")
    ap.add_argument("--compat", default="runs/stage2/kill_dev_compat.npz")
    ap.add_argument("--mine", default="runs/stage2/kill_dev_pages.json")
    ap.add_argument("--out", default="")
    ap.add_argument("--min_sim", type=float, default=0.4)
    a = ap.parse_args()
    ds = ROOT / a.set
    pieces = load_dataset(ds, load_manifest(ds), workers=8)
    length = max(p.ink.shape[1] for p in pieces) // ps.BIN + 1
    pos = {p.id: i for i, p in enumerate(pieces)}
    z = np.load(ROOT / a.compat); ids = [str(x) for x in z["ids"]]; L = z["L"]
    S = np.stack([ps.signature(pieces[pos[i]], length) for i in ids]); W = np.array([pieces[pos[i]].height for i in ids])
    best = np.max(np.where(np.isfinite(L), L, -1e9), 1)
    s = Settings(method="tsp", break_logodds=float(np.percentile(best, 15)), time_limit=30)
    sol = solve_pages(ids, L, S, s, W, 2480.0, a.min_sim)
    out = ROOT / (a.out or str(Path(a.mine).with_name(Path(a.mine).stem.replace("_pages", "") + "_phase1pages.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"chains": sol.chains, "flipped": list(sol.flipped), "joins": []}))
    gt = GroundTruth.load(ds / "ground_truth.json")
    from strip.contract import Solution
    comp = [("Phase 1 solve_pages", sol)]
    if a.mine:
        mine = json.loads((ROOT / a.mine).read_text())
        comp.append(("assemble_pages.py", Solution(chains=mine["chains"], flipped=[], joins=[])))
    if not (ds / "ground_truth.json").exists():
        comp = []
    for name, so in comp:
        ev = evaluate(gt, so)
        print(f"{name:22s} groups {len(so.chains):4d} | page ARI {ev['page_ari']:.3f} | neighbour {ev['neighbor_accuracy']:.3f}"
              f" | chains per page {ev['mean_chains_per_page']:.2f} | perfect pages {ev['perfect_page_rate']:.3f}")
    print("->", out)


if __name__ == "__main__":
    main()

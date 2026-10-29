"""Page grouping with layout cues (tint, line pitch, x-height, strip width) on
the learned compatibility: mixed pile, TSP with a break cost. Weight chosen on
D3 (development), then applied to D1/D2. Reports page ARI, neighbour accuracy,
join precision, chains per page."""
import json, sys
from pathlib import Path
import numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.evaluate import evaluate
from strip.features import _layout
from strip.global_solve import Settings, global_solve

def cues(name):
    path = Path(f"runs/global_solve/cues_{name}.npz")
    if not path.exists():
        from strip.pieces import load_dataset
        pieces = load_dataset(Path(f"data/{name}"), load_manifest(Path(f"data/{name}")), workers=4)
        F = []
        for p in pieces:
            first_gap, last_gap, pitch, xh = _layout(p)
            F.append([*np.asarray(p.tint, float)[:3], pitch, xh, p.height])
        np.savez(path, ids=np.array([p.id for p in pieces]), F=np.array(F))
    z = np.load(path)
    return {str(i): f for i, f in zip(z["ids"], z["F"])}

def run(name, weights, brk=None):
    z = np.load(f"runs/compat/{name}.npz"); ids = [str(x) for x in z["ids"]]
    if brk is None:   # data-driven break: 15th percentile of each strip's best score
        L = z["L"]; best = np.max(np.where(np.isfinite(L), L, -1e9), axis=1)
        brk = float(np.percentile(best, 15))
    gt = GroundTruth.load(f"data/{name}/ground_truth.json")
    cmap = cues(name); F = np.array([cmap[p] for p in ids])
    out = []
    for w in weights:
        sol = global_solve(ids, z["L"], False, Settings(method="tsp", break_logodds=brk, cue_weight=w, time_limit=30),
                           page_cues=F if w else None)
        ev = evaluate(gt, sol)
        r = dict(name=name, weight=w, brk=brk, page_ari=ev["page_ari"], nb=ev["neighbor_accuracy"],
                 join_precision=ev["join_precision"], chains_per_page=ev["mean_chains_per_page"],
                 chains=len(sol.chains), lit=ev["literature_accuracy"])
        out.append(r); print(json.dumps(r), flush=True)
    return out

if __name__ == "__main__":
    rows = run("s_cdip", [0.0, 0.25, 0.5, 1.0])
    best = max(rows, key=lambda r: r["page_ari"])["weight"]
    for name in ["s_marques", "s_isri_ocr"]:
        rows += run(name, sorted({0.0, best}))
    json.dump(rows, open("runs/global_solve/page_cues.json", "w"), indent=1)

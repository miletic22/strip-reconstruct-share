"""Off-centre Serbian test set (data/shred_sr_test: settings away from the training
centre, blank margin strips kept, half the strips upside down): how much of the loss
is the blank strips and how much the change in strip appearance.

    uv run python model1_reassembly/solver_studies/offcentre.py [out.json]

Uses the dense compat file runs/compat/shred_sr_test.npz (EdgeNet v1, both views).
Blank: share of dark pixels below 0.002, as in model1_reassembly/large_piles/run_pile.py.
  top1           whole-pile top-1 of the true right neighbour, upright views
  single_given   single-page accuracy, orientation given (upright views only, TSP)
each over all strips and over inked strips only (blank strips removed before solving; only
inked strips that touch on the page count as true neighbours, not two strips either side of a
removed blank), for
the off-centre set and, for comparison, the central 4 mm set (which drops blank margin
strips at shredding but keeps blank strips inside the page)."""
import json
import sys
from pathlib import Path

import numpy as np

from strip.benchmark import order_accuracy
from strip.contract import GroundTruth, load_manifest
from strip.global_solve import Compat, Settings, order_nodes
from strip.pieces import _load_one

DS = Path("data/shred_sr_test")
NPZ = Path("runs/compat/shred_sr_test.npz")
CENTRE_DS = Path("runs/deep/sr_test_4mm")                # the central 4 mm set, for a like-for-like comparison
CENTRE_NPZ = Path("runs/compat/sr_test_4mm.npz")


def evaluate(ds: Path, npz: Path) -> dict:
    z = np.load(npz)
    flips = bool(z["flips"])
    ids = [str(x) for x in z["ids"]]
    pos = {p: k for k, p in enumerate(ids)}
    gt = GroundTruth.load(ds / "ground_truth.json")
    ink = {}
    for e in load_manifest(ds)["pieces"]:
        q = _load_one((e["id"], ds / e["file"]))
        ink[q.id] = float((q.ink > 0.5).mean())
    blank = {p: ink[p] < 0.002 for p in ids}
    # the upright view of each strip
    up = {p: 2 * pos[p] + int(gt.pieces[p].flipped) for p in ids} if flips else pos
    L = np.where(np.isfinite(z["L"]), z["L"], -1e4).astype(np.float64)
    np.fill_diagonal(L, -1e4)
    if flips:                                                         # a strip cannot follow its own other view
        for p in ids:
            L[2 * pos[p], 2 * pos[p] + 1] = L[2 * pos[p] + 1, 2 * pos[p]] = -1e4

    pages = {pid: [s for s in pg.strip_ids if s is not None] for pid, pg in gt.pages.items()}
    margin = set()                                                    # blank strips at a page's left or right edge
    for strips in pages.values():
        for i, p in enumerate(strips):
            if blank[p] and (all(blank[q] for q in strips[:i]) or all(blank[q] for q in strips[i + 1:])):
                margin.add(p)
    joins = [(a, b) for s in pages.values() for a, b in zip(s, s[1:])]
    best = L.argmax(1)
    hit = np.array([best[up[a]] == up[b] for a, b in joins])
    inked = np.array([not blank[a] and not blank[b] for a, b in joins])
    no_margin = np.array([a not in margin and b not in margin for a, b in joins])

    s = Settings(method="tsp", time_limit=5.0)

    def solve(strips):
        nodes = np.array([up[p] for p in strips])
        sub = Compat.from_dense(L[np.ix_(nodes, nodes)], False)
        return [strips[v] for v in order_nodes(sub, s, mixed=False)[0]]

    acc_all, acc_ink = [], []
    for strips in pages.values():
        if len(strips) >= 2:
            rng = np.random.default_rng(len(acc_all))
            acc_all.append(order_accuracy(solve(list(rng.permutation(strips))), strips))
        ins = [p for p in strips if not blank[p]]
        if len(ins) >= 2:
            rng = np.random.default_rng(1000 + len(acc_ink))
            order = solve(list(rng.permutation(ins)))
            touching = {(a, b) for a, b in zip(strips, strips[1:]) if not blank[a] and not blank[b]}
            if touching:
                found = {(a, b) for a, b in zip(order, order[1:])}
                acc_ink.append(len(touching & found) / len(touching))
    return {"strips": len(ids), "blank": int(sum(blank.values())), "blank_margin": len(margin),
            "joins": len(joins), "inked_joins": int(inked.sum()),
            "top1_all": round(float(hit.mean()), 4), "top1_inked": round(float(hit[inked].mean()), 4),
            "top1_without_margin_blanks": round(float(hit[no_margin].mean()), 4),
            "single_given_all": round(float(np.mean(acc_all)), 4), "single_given_inked": round(float(np.mean(acc_ink)), 4),
            "pages": len(acc_all)}


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/global_solve/offcentre.json")
    res = {"off_centre": evaluate(DS, NPZ), "centre": evaluate(CENTRE_DS, CENTRE_NPZ), "note": __doc__.split("\n\n")[1]}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "note"}))


if __name__ == "__main__":
    main()

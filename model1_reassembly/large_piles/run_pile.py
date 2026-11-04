"""Large-pile pipeline on a shortlist compat file (strip.scale), with flips:

  1. blank strips set aside (no ink: nothing on them can place them)
  2. ordered fragments from the TSP with a data-driven break cost (cluster strategy)
  3. fragments grouped into pages by ink-profile signature (min_sim 0.4, chosen on D3)
  4. each page's fragments ordered by one GTSP
  5. join confidence by margin, the review rule chosen on the dev pool; with a join
     calibration file (strip.join_cal), the margin is turned into a probability that the join is right

Reports shortlist recall, compatibility top-1, neighbour accuracy (all joins and
joins between inked strips, orientation-agnostic per page), page ARI, perfect
pages, review share for 99% / 99.9% join precision, and time per stage. A real pile has no
ground_truth.json: then only the solution is written (<out>_solution.json), and out.json holds
the blank-strip count, the number of joins and the timing, marked "scored": false.
usage: run_pile.py <dataset_dir> <sparse.npz> [out.json] [page_width_px] [min_sim] [break_pct] [blank_ink] [join_cal.json]
page_width_px: the page's extent across the cuts (A4 at 300 dpi: 2480 fed normally, 3508 fed sideways).
min_sim: the page-signature similarity needed to merge fragments (default 0.4; above 1 = no merging).
break_pct: the break cost, as a percentile of the views' best candidate log-odds (default 15).
blank_ink: share of dark pixels below which a strip is set aside as blank (default 0.002; 0 keeps
every strip, for sideways piles where the cut edge alone can place a blank strip).
join_cal.json: models/scale/pile_join_cal_<feed>.json; without it the joins keep the raw margin
confidence, which ranks joins but is not a probability."""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import json, sys, time
from pathlib import Path

import numpy as np
from page_signatures import BIN, bins, light, signature  # noqa: E402

from strip.contract import GroundTruth, load_manifest, provenance
from strip.evaluate import evaluate
from strip import join_cal
from strip.global_solve import Compat, Settings, review_budget, review_order, solve_pages
from strip.pieces import load_dataset
from strip.weights import record

BLANK_INK = 0.002          # share of dark pixels below which a strip counts as blank


def main():
    ds, npz = Path(sys.argv[1]), Path(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("runs/scale") / f"{ds.name}.json"
    page_width = float(sys.argv[4]) if len(sys.argv) > 4 else 2480.0
    min_sim = float(sys.argv[5]) if len(sys.argv) > 5 else 0.4
    break_pct = float(sys.argv[6]) if len(sys.argv) > 6 else 15.0
    blank_ink = float(sys.argv[7]) if len(sys.argv) > 7 else BLANK_INK
    cal = join_cal.load(Path(sys.argv[8])) if len(sys.argv) > 8 else None
    res, t = {}, {}
    z = np.load(npz)
    ids = [str(x) for x in z["ids"]]
    n = len(ids)
    gp = ds / "ground_truth.json"
    gt = GroundTruth.load(gp) if gp.exists() else None             # a real pile has none: solve only
    pos = {p: k for k, p in enumerate(ids)}
    up = lambda p: 2 * pos[p] + int(gt.pieces[p].flipped)          # the piece's upright view

    t0 = time.time()
    # features only: holding every strip's image would need ~2.3 MB a strip (70 GB on a harsh 14k pile)
    pieces = {p.id: p for p in load_dataset(ds, load_manifest(ds), workers=4, then=light)}
    blank = np.array([pieces[p].dark < blank_ink for p in ids])
    length = max(p.ink.shape[1] for p in pieces.values()) // BIN + 1
    S = np.stack([signature(pieces[p], length) for p in ids]).astype(np.float32)
    nbin = np.array([bins(pieces[p]) for p in ids])          # a turned strip is read back within these
    W = np.array([pieces[p].height for p in ids], np.float64)
    t["features"] = time.time() - t0

    idx, val = z["idx"], z["val"]
    if gt is not None:
        # true joins, as (view i, view j) with j directly after i; each also has its mirror
        truth = []
        for page in gt.pages.values():
            s = [x for x in page.strip_ids if x is not None]
            truth += list(zip(s, s[1:]))
        I = np.array([up(a) for a, b in truth])
        J = np.array([up(b) for a, b in truth])
        inked = np.array([not blank[pos[a]] and not blank[pos[b]] for a, b in truth])
        hit = (idx[I] == J[:, None])
        res["shortlist_recall"] = float(hit.any(1).mean())
        res["shortlist_recall_inked"] = float(hit[inked].any(1).mean())
        res["top1"] = float((idx[I, 0] == J).mean())
        res["top1_inked"] = float((idx[I, 0] == J)[inked].mean())
    res["blank_strips"] = int(blank.sum())

    # blank strips: no candidates in or out, so they stay single
    bview = np.repeat(blank, 2)
    val = np.where(bview[:, None] | bview[np.maximum(idx, 0)], -np.inf, val)
    compat = Compat.from_topk(np.where(np.isfinite(val), idx, -1), val, flips=True)
    best = val[~bview].max(1)
    brk = float(np.percentile(best[np.isfinite(best)], break_pct))
    s = Settings(method="tsp", strategy="cluster", break_logodds=brk, time_limit=20, confidence="margin")
    t0 = time.time()
    sol = solve_pages(ids, compat, S, s, W, page_width, min_sim, allow_flips=True, lengths=nbin)
    t["solve"] = time.time() - t0
    if cal is not None:          # strictly increasing: the review order is unchanged
        p = join_cal.apply(cal, np.array([c for *_, c in sol.joins]))
        sol.joins = [(a, b, float(q)) for (a, b, _), q in zip(sol.joins, p)]
    info = json.loads(str(z["info"])) if "info" in z else {}
    models = info.pop("models", {})          # each stage's model files, as it loaded them
    if cal is not None:
        models["join_calibration"] = record(sys.argv[8])
    sol.provenance = provenance(join_cal.KIND if cal is not None else s.confidence, s, models, sys.argv[1:])
    if gt is None:
        res.update(scored=False, note="no ground_truth.json: solution only, no accuracy measured",
                   n_joins=len(sol.joins), timing={**{k: round(v, 1) for k, v in t.items()}, **info})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        sol.save(out.with_name(out.stem + "_solution.json"))
        print(json.dumps(res, indent=1))
        return
    ev = evaluate(gt, sol)
    res.update(neighbour=ev["neighbor_accuracy"], strict=ev["strict_neighbor_acc"], page_ari=ev["page_ari"],
               perfect_pages=ev["perfect_page_rate"], chains_per_page=ev["mean_chains_per_page"])

    # joins: correct if they are a true contact read either way round (a page turned as a whole)
    flipped = set(sol.flipped)
    view = lambda p: 2 * pos[p] + int(p in flipped)
    good = set(zip(I.tolist(), J.tolist())) | {(j ^ 1, i ^ 1) for i, j in zip(I.tolist(), J.tolist())}
    joins = [(view(a), view(b), c) for a, b, c in sol.joins]
    ok = np.array([(a, b) in good for a, b, _ in joins])
    found = {(a, b) for a, b, _ in joins}
    rec = np.array([(i, j) in found or (j ^ 1, i ^ 1) in found for i, j in zip(I, J)])
    res["true_joins_recovered"] = float(rec.mean())
    res["true_joins_recovered_inked"] = float(rec[inked].mean())
    res["join_precision"] = float(ok.mean())
    conf = np.array([c for *_, c in joins])
    o = review_order(conf, conf, "margin")
    res["review_99"], res["review_999"] = review_budget(o, ok, 0.99), review_budget(o, ok, 0.999)
    res["n_joins"] = int(len(ok))
    res["timing"] = {**{k: round(v, 1) for k, v in t.items()}, **info}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    # per strip, for the story page: blank, and whether its join to its true right neighbour was found
    found_join = {(I[k], J[k]): bool(rec[k]) for k in range(len(I))}
    detail = []
    for pid, page in gt.pages.items():
        s_ids = [x for x in page.strip_ids if x is not None]
        row = []
        for k, p in enumerate(s_ids):
            nxt = found_join.get((up(p), up(s_ids[k + 1]))) if k + 1 < len(s_ids) else None
            row.append([int(blank[pos[p]]), None if nxt is None else int(nxt)])
        detail.append({"page": pid, "strips": row})
    out.with_name(out.stem + "_detail.json").write_text(json.dumps({"pages": detail}))
    sol.save(out.with_name(out.stem + "_solution.json"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

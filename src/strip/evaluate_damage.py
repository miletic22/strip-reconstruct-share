"""Score a solution at the level of the damage (model1_reassembly/docs/damage_model.md).

Works on datasets made with `strip.shredder --damage ...`, whose ground_truth.json
carries, besides the contract fields:
  damage        per piece: the damage it carries (torn, missing, duplicate_of,
                junk, wrinkle, fold, stamp, ...)
  damage_pages  per page: page-level damage (stamp, signature, stain)
  segments      per torn strip: its fragments with their true y extents
Pseudo-pages: photocopy twins are '<page>#copy', fragments of a torn strip
other than its anchor are '<page>#frag<strip>.<segment>', junk is '_junk/<id>'.

Metrics (all in [0, 1] unless noted):
  by_damage            neighbour accuracy of true pairs, split by the damage on
                       either piece ('clean' = neither carries any)
  twins                content-equivalent accuracy on pages with a photocopy:
                       a join counts if both pieces show the same content page
                       and b starts where a ends (so a twin with identical cuts
                       is as good as the original); the share of joins linking
                       original and copy; twin-strip detection if given
  junk                 share of junk pieces joined to a real piece, share of
                       joins that touch junk
  missing              gap flags against joins across a missing strip:
                       precision (flag on a gap join), precision against any
                       wrong join, recall, and the error of the estimated count
  torn                 fragment placement: share of fragments whose solver
                       neighbour is a piece of an adjacent strip of the same
                       page overlapping it in y ('column' placement), and, if
                       y placements are given, the offset error in px

Orientation: as in evaluate.py, a contact read upside down (b above a, both
pieces wrongly oriented) is the same contact.

CLI: python -m strip.evaluate_damage <dataset> <solution.json> [--flags flags.json]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .contract import GroundTruth, Solution
from .evaluate import true_pairs


def load_damage(dataset: Path) -> dict:
    data = json.loads((Path(dataset) / "ground_truth.json").read_text())
    return {k: data.get(k, {}) for k in ("damage", "damage_pages", "segments")}


def base_page(page_id: str) -> str:
    """Page id without '#copy' / '#frag...' suffixes."""
    return page_id.split("#")[0]


def _joins(sol: Solution, gt: GroundTruth) -> set[tuple[str, str]]:
    """Solution joins in canonical (upright) form."""
    flipped = set(sol.flipped)
    ok = {p: (p in flipped) == t.flipped for p, t in gt.pieces.items()}
    out = set()
    for c in sol.chains:
        for a, b in zip(c, c[1:]):
            out.add((b, a) if not ok.get(a, True) and not ok.get(b, True) else (a, b))
    return out


def by_damage(gt: GroundTruth, sol: Solution, damage: dict) -> dict:
    """Neighbour accuracy of true pairs split by damage type on either piece."""
    joins = _joins(sol, gt)
    tot, hit = Counter(), Counter()
    for (a, b), kind in true_pairs(gt).items():
        types = set(damage.get(a, {})) | set(damage.get(b, {}))
        if kind == "gap":
            types.add("missing")
        for t in (types or {"clean"}):
            tot[t] += 1
            hit[t] += (a, b) in joins
    return {t: {"n": tot[t], "accuracy": hit[t] / tot[t]} for t in sorted(tot)}


def twins(gt: GroundTruth, sol: Solution, damage: dict,
          detected: list[tuple[str, str]] | None = None, tol_px: float = 3.0) -> dict:
    """Pages that have a photocopy ('<page>#copy', shredded on its own).

    content_accuracy: a join counts if its two pieces are from the same content
    page (original or copy) and b starts where a ends (|y_bottom(a) - y_top(b)| <=
    tol_px). With identical cut positions a twin's neighbour therefore counts;
    with separate cuts (the simulator's photocopies) only true contacts count.
    cross_copy_joins: share of joins on these pages that link original and copy.
    Twin strips are pieces with the same content page and the same cut
    positions; detection is scored against them if any exist."""
    copies = {base_page(p) for p in gt.pages if "#copy" in p}
    on = {p for p, t in gt.pieces.items() if base_page(t.page_id) in copies}
    instances = 0
    for pid, pg in gt.pages.items():
        if base_page(pid) in copies and "#frag" not in pid:
            present = [x for x in pg.strip_ids if x is not None]
            instances += max(len(present) - 1, 0)
    good = cross = n = 0

    def key(p):
        t = gt.pieces[p]
        return base_page(t.page_id), round(t.y_top / tol_px), round(t.y_bottom / tol_px)

    true_keys = {(key(a), key(b)) for a, b in true_pairs(gt) if a in on and b in on}
    for a, b in _joins(sol, gt):
        if a not in on or b not in on:
            continue
        ta, tb = gt.pieces[a], gt.pieces[b]
        if base_page(ta.page_id) != base_page(tb.page_id):
            continue
        n += 1
        cross += ("#copy" in ta.page_id) != ("#copy" in tb.page_id)
        good += (key(a), key(b)) in true_keys or abs(ta.y_bottom - tb.y_top) <= tol_px
    true_twins = set()
    by_key = defaultdict(list)
    for p in on:
        t = gt.pieces[p]
        if "#frag" in t.page_id:          # torn fragments are not whole twin strips
            continue
        by_key[(base_page(t.page_id), round(t.y_top / tol_px), round(t.y_bottom / tol_px))].append(p)
    for group in by_key.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                true_twins.add(tuple(sorted((group[i], group[j]))))
    out = {"pages_with_copy": len(copies), "pairs": instances,
           "content_accuracy": min(good, instances) / max(instances, 1),
           "cross_copy_joins": cross / max(n, 1), "twin_strip_pairs": len(true_twins)}
    if detected is not None:
        det = {tuple(sorted(x)) for x in detected}
        out["detected"] = len(det)
        out["detection_precision"] = len(det & true_twins) / max(len(det), 1)
        out["detection_recall"] = len(det & true_twins) / max(len(true_twins), 1) if true_twins else None
    return out


def junk(gt: GroundTruth, sol: Solution) -> dict:
    is_junk = {p for p, t in gt.pieces.items() if t.page_id.startswith("_junk")}
    touched, n_junk_joins, n_joins = set(), 0, 0
    for c in sol.chains:
        for a, b in zip(c, c[1:]):
            n_joins += 1
            if (a in is_junk) != (b in is_junk):
                n_junk_joins += 1
                touched.add(a if a in is_junk else b)
    return {"junk_pieces": len(is_junk), "junk_joined_rate": len(touched) / max(len(is_junk), 1),
            "joins_touching_junk": n_junk_joins / max(n_joins, 1)}


def missing(gt: GroundTruth, sol: Solution, flags: list[dict] | None,
            est_missing: int | None = None) -> dict:
    """Gap flags ({'after': id, 'before': id} in solution order) against the joins
    that span a missing strip. est_missing: the solver's total estimated count."""
    pairs = true_pairs(gt)
    joins = _joins(sol, gt)
    gap_joins = {p for p, k in pairs.items() if k == "gap"} & joins
    true_missing = sum(1 for pid, pg in gt.pages.items() if "#" not in pid and not pid.startswith("_junk")
                       for x in pg.strip_ids if x is None)
    out = {"true_missing_strips": true_missing, "gap_joins_in_solution": len(gap_joins)}
    if flags is not None:
        fl = set()
        for f in flags:
            a, b = f["after"], f["before"]
            fl.add((a, b))
            fl.add((b, a))
        flagged = {j for j in joins if j in fl}
        wrong = {j for j in flagged if j not in pairs or pairs[j] == "gap"}
        out.update(flags=len(flagged),
                   precision_gap=len(flagged & gap_joins) / max(len(flagged), 1),
                   precision_any_error=len(wrong) / max(len(flagged), 1),
                   recall_gap=len(flagged & gap_joins) / max(len(gap_joins), 1))
    if est_missing is not None:
        out["estimated_missing"] = est_missing
        out["count_error"] = abs(est_missing - true_missing) / max(true_missing, 1)
    return out


def torn(gt: GroundTruth, sol: Solution, segments: dict,
         placement: dict[str, float] | None = None) -> dict:
    """Fragment placement. A piece's true extent is its segment (fragments) or the
    full strip; a fragment is 'placed' if a solver neighbour is a piece of an
    adjacent strip of the same page that overlaps it in y."""
    extent, frag = {}, set()
    for anchor, s in segments.items():
        for f in s["fragments"]:
            extent[f["piece_id"]] = (base_page(s["page_id"]), s["strip_index"], f["y0_px"], f["y1_px"])
            frag.add(f["piece_id"])
    for pid, t in gt.pieces.items():
        if pid not in extent and not t.page_id.startswith("_junk"):
            extent[pid] = (base_page(t.page_id), t.strip_index, 0.0, float("inf"))
    nbrs = defaultdict(set)
    for c in sol.chains:
        for a, b in zip(c, c[1:]):
            nbrs[a].add(b)
            nbrs[b].add(a)

    def touches(a, b):
        if a not in extent or b not in extent:
            return False
        pa, sa, y0a, y1a = extent[a]
        pb, sb, y0b, y1b = extent[b]
        return pa == pb and abs(sa - sb) == 1 and min(y1a, y1b) > max(y0a, y0b)

    placed = [any(touches(f, n) for n in nbrs[f]) for f in frag if f in gt.pieces]
    out = {"fragments": len(placed), "column_placement": float(np.mean(placed)) if placed else 1.0}
    if placement:
        err = [abs(placement[f] - extent[f][2]) for f in frag if f in placement]
        out["offset_mae_px"] = float(np.mean(err)) if err else float("nan")
    return out


def evaluate_damage(dataset: Path, sol: Solution, flags: list[dict] | None = None,
                    est_missing: int | None = None, twin_pairs=None, placement=None) -> dict:
    gt = GroundTruth.load(Path(dataset) / "ground_truth.json")
    d = load_damage(dataset)
    return {"by_damage": by_damage(gt, sol, d["damage"]),
            "twins": twins(gt, sol, d["damage"], twin_pairs),
            "junk": junk(gt, sol),
            "missing": missing(gt, sol, flags, est_missing),
            "torn": torn(gt, sol, d["segments"], placement)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Damage-level scores of a solution")
    ap.add_argument("dataset", type=Path)
    ap.add_argument("solution", type=Path)
    ap.add_argument("--flags", type=Path, help="gap flags json (list of {after, before})")
    args = ap.parse_args()
    flags = json.loads(args.flags.read_text()) if args.flags else None
    print(json.dumps(evaluate_damage(args.dataset, Solution.load(args.solution), flags), indent=1))


if __name__ == "__main__":
    main()

"""One command for a pile of strips: detect how it was fed, then run the matching pipeline.

    uv run python model1_reassembly/large_piles/solve_pile.py <pile> <out_dir> [--oracle-feed]

1. Feed: strip.feed_net gives each inked strip a log-odds of having been fed sideways. The pile
   is decided from the confident strips only (|log-odds| over CONFIDENT): under 5% of them
   sideways, normal; over 95%, sideways; anything between is mixed and is split strip by strip.
   Weak calls are left out because a strip that holds only a ruled line (a table border running
   along a normal-feed strip) looks like a text line on its side: on the normal dev pile 7.4% of
   inked strips came out sideways, nearly all of them weakly, and the whole pile was split
   (model1_reassembly/docs/feed_routing.md). In a mixed pile, confident strips go by their call;
   uncertain strips, and strips with too little ink for the detector, go by their length as
   extracted (scan margins excluded): an A4 page fed sideways gives strips about 2480 px long,
   fed normally about 3508 px (under LENGTH_PX: sideways).
2. Each part runs its own frozen pipeline: strip.scale, pile_contour.py, pile_rerank.py
   (full-resolution cut contour with edge roughness), then run_pile.py with blank strips kept:
     normal    models/deep/edgenet_s0.pt, page width 2480 px, ink-profile grouping 0.4, break at
               the 15th percentile (model1_reassembly/docs/normal_pile_v2_frozen.md);
     sideways  the sideways-only EdgeNet, 3508 px, grouping off, break at the 15th percentile
               (model1_reassembly/docs/sideways_pile_frozen.md, freeze 3).
3. With ground truth present, the parts' joins are scored together against the whole pile
   (true joins as in run_pile.py) -> <out_dir>/result.json.
Parts are written as datasets under <out_dir> (pieces linked, not copied); feature caches go to
<out_dir>/cache, named by a hash of the dataset's path and manifest (strip.dscache).
--oracle-feed routes by <pile>/feed_truth.json instead of the detector, to measure what the
detector's mistakes cost."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth
from strip.feed_net import pile_decision, strip_logodds, dataset_windows
from strip.global_solve import review_budget, review_order

ROOT = Path(__file__).resolve().parents[2]
LARGE = ROOT / "model1_reassembly/large_piles"
PIPE = {
    "normal": {"edgenet": ROOT / "models/deep/edgenet_s0.pt", "cal": ROOT / "models/deep/calibration_s0.json",
               "rerank": ROOT / "models/scale/pile_rerank_normal.joblib", "run": ["2480", "0.4", "15", "-1"]},
    "sideways": {"edgenet": ROOT / "models/deep/edgenet_s0_sidewaysonly.pt", "cal": ROOT / "models/deep/calibration_s0_sidewaysonly.json",
                 "rerank": ROOT / "models/scale/pile_rerank_sideways9.joblib", "run": ["3508", "2", "15", "-1"]},
}
LENGTH_PX = 3000
CONFIDENT = 1.5               # |log-odds| above which a strip's feed call is trusted (dev piles)


def lengths(pile: Path, ids: list[str]) -> dict[str, int]:
    """Each strip's length in px as extracted (strip.pieces: deskewed, cropped to the paper),
    so the scan's margins around the strip do not count."""
    from concurrent.futures import ProcessPoolExecutor
    from strip.pieces import _load_one
    files = {e["id"]: e["file"] for e in json.loads((pile / "manifest.json").read_text())["pieces"]}
    with ProcessPoolExecutor(4) as ex:
        return {p.id: p.width for p in ex.map(_load_one, [(i, pile / files[i]) for i in ids], chunksize=8)}


def route(ids: list[str], lo: np.ndarray, length_of) -> tuple[dict, set[str], dict[str, int]]:
    """The pile's feed decision and the strips that go to the sideways part.

    lo: feed_net log-odds per strip (NaN: too little ink). The pile is decided from the strips
    with |lo| > CONFIDENT. Only for a mixed pile is each strip routed: confident strips by
    their call, the rest by length_of(ids) -> {id: px} (LENGTH_PX). Returns (decision,
    sideways ids, lengths looked up)."""
    sure = np.isfinite(lo) & (np.abs(lo) > CONFIDENT)
    dec = pile_decision(np.where(sure, lo, np.nan))
    dec["confident_strips"] = dec.pop("inked_strips")
    dec["inked_strips"] = int(np.isfinite(lo).sum())
    if dec["feed"] != "mixed":
        return dec, (set(ids) if dec["feed"] == "sideways" else set()), {}
    L = length_of([i for i, s in zip(ids, sure) if not s])
    side = {i for i, v, s in zip(ids, lo, sure) if s and v > 0} | {i for i, n in L.items() if n < LENGTH_PX}
    return dec, side, L


def sh(*args):
    """Run a step with this interpreter from the repo root; paths in args must be absolute."""
    args = [str(a) for a in args]
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


def subset(pile: Path, ids: set[str], out: Path) -> None:
    man = json.loads((pile / "manifest.json").read_text())
    man["pieces"] = [e for e in man["pieces"] if e["id"] in ids]
    for e in man["pieces"]:
        dst = out / e["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = (pile / e["file"]).resolve()
        if os.path.lexists(dst) and not (dst.is_symlink() and Path(os.readlink(dst)) == src):
            dst.unlink()             # dangling, or a link into another pile
        if not os.path.lexists(dst):
            os.symlink(src, dst)
    (out / "manifest.json").write_text(json.dumps(man))
    gp = pile / "ground_truth.json"
    if gp.exists():
        g = json.loads(gp.read_text())
        g["pieces"] = {k: v for k, v in g["pieces"].items() if k in ids}
        for p in g["pages"].values():
            p["strip_ids"] = [x if x in ids else None for x in p["strip_ids"]]
        g["pages"] = {k: p for k, p in g["pages"].items() if any(x is not None for x in p["strip_ids"])}
        (out / "ground_truth.json").write_text(json.dumps(g))


def run_part(kind: str, ds: Path, out: Path) -> Path:
    c = PIPE[kind]
    sparse = out / f"{ds.name}_sparse.npz"
    if not sparse.exists():
        sh("-m", "strip.scale", ds, sparse, "--edgenet", c["edgenet"], "--calibration", c["cal"])
    contour = out / f"{ds.name}_contour.npz"
    if not contour.exists():
        sh(LARGE / "pile_contour.py", ds, sparse, contour)
    compat = out / f"{ds.name}_rerank.npz"
    if not compat.exists():
        sh(LARGE / "pile_rerank.py", "apply", ds, contour, compat, "--model", c["rerank"])
    res = out / f"{ds.name}.json"
    if not res.exists():
        sh(LARGE / "run_pile.py", ds, compat, res, *c["run"])
    return res


def score(pile: Path, parts: dict[str, Path]) -> dict:
    gt = GroundTruth.load(pile / "ground_truth.json")
    good, truth = set(), []
    for page in gt.pages.values():
        s = [x for x in page.strip_ids if x is not None]
        truth += list(zip(s, s[1:]))
    good = set(truth) | {(b, a) for a, b in truth}
    joins = []
    for kind, res in parts.items():
        sol = json.loads(res.with_name(res.stem + "_solution.json").read_text())
        joins += [(a, b, c) for a, b, c in sol["joins"]]
    ok = np.array([(a, b) in good for a, b, _ in joins])
    found = {(a, b) for a, b, _ in joins} | {(b, a) for a, b, _ in joins}
    rec = np.array([(a, b) in found for a, b in truth])
    conf = np.array([c for *_, c in joins])
    o = review_order(conf, conf, "margin")
    return {"joins": int(len(ok)), "join_precision": float(ok.mean()), "true_joins": len(truth),
            "true_joins_recovered": float(rec.mean()), "review_99": review_budget(o, ok, 0.99),
            "review_999": review_budget(o, ok, 0.999),
            "accepted_without_review_999": int(round(len(ok) * (1 - review_budget(o, ok, 0.999))))}


def main():
    pile, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ids, X, owner = dataset_windows(str(pile), out / "cache")
    lo = strip_logodds(len(ids), X, owner)
    dec, side, L = route(ids, lo, lambda some: lengths(pile, some))
    print("feed:", dec, flush=True)
    if "--oracle-feed" in sys.argv:
        side = {i for i, f in json.loads((pile / "feed_truth.json").read_text()).items() if f == "sideways"}
        dec["feed"] = "mixed"
    if dec["feed"] == "normal":
        groups = {"normal": set(ids)}
    elif dec["feed"] == "sideways":
        groups = {"sideways": set(ids)}
    else:
        groups = {"normal": set(ids) - side, "sideways": side}
    report = {"pile": str(pile), "feed": dec, "parts": {}}
    ft = pile / "feed_truth.json"
    if ft.exists():
        truth = json.loads(ft.read_text())
        inked = [i for i, v in zip(ids, lo) if np.isfinite(v)]
        report["feed"]["strip_accuracy_inked"] = float(np.mean([(i in side) == (truth[i] == "sideways") for i in inked]))
        report["feed"]["misrouted_inked"] = int(sum((i in side) != (truth[i] == "sideways") for i in inked))
        report["feed"]["misrouted_all"] = int(sum((i in side) != (truth[i] == "sideways") for i in ids))
        report["feed"]["length_rule_accuracy"] = float(np.mean([(i in side) == (truth[i] == "sideways") for i in L])) if L else None
    results = {}
    for kind, g in groups.items():
        ds = out / f"{out.name}_{kind}"
        subset(pile, g, ds)
        results[kind] = run_part(kind, ds, out)
        report["parts"][kind] = {"strips": len(g), **json.loads(results[kind].read_text())}
    if (pile / "ground_truth.json").exists():
        report["combined"] = score(pile, results)
    (out / "result.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in report if k != "parts"}, indent=1))


if __name__ == "__main__":
    main()

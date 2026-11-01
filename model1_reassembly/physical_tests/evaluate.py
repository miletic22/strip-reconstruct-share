"""EdgeNet alone vs EdgeNet plus the frozen physical channels, on one set.

    uv run python model1_reassembly/physical_tests/evaluate.py <set> [--variants edge edge+contour ...] [--mixed]
        [--pages N] [--save-npz]

Terms come from the calibration of the set's family (fit.py): calib_real.json for
D1-D3, calib_sr.json for the no-flip Serbian sets, calib_sr_flip.json for the flip
sets. Channel weights are those chosen on the dev sets (WEIGHTS below; 1 = plain sum).
Metrics, from strip.deep.bench's own functions on the in-memory L (the same as
`python -m strip.deep.bench <dataset> <npz> --mixed` on a saved npz; --save-npz writes
those files):
  single-page TSP (no flips) or GTSP over views (flips): mean, sd, CI, per page
  whole-pile row top-1 of the true successor, overall and by cut kind (Serbian sets,
    from cuts.json: text / sparse / blank, and gap)
  ECE of sigmoid(L) over each row's top 5 (bench.calibration_report)
  mixed pile (--mixed): neighbour accuracy and the review share for 99% / 99.9%
  paired per-page comparison with "edge": mean gain, bootstrap CI, Wilcoxon p
"""
import argparse
import json
import time

import numpy as np
from scipy.stats import wilcoxon

from common import OUT, ROOT, SETS, baseline, feats
from strip.contract import GroundTruth
from strip.deep import bench
from strip.physical import combine, contour_llr, ends_llr, positives, views

FAMILY = {"s_cdip": "real", "s_isri_ocr": "real", "s_marques": "real",
          "sr_dev_duplex": "sr", "sr_dev_4mm": "sr", "sr_test_4mm": "sr", "sr_full_front": "sr", "sr_full_duplex": "sr",
          "shred_sr_dev_damaged": "sr_flip", "shred_sr_test": "sr_flip", "shred_sr_test_damaged": "sr_flip"}
# weight of each channel's llr in the sum, per family; chosen on the dev sets (README)
WEIGHTS = {"real": {"contour": 1.0, "ends": 1.0}, "sr": {"contour": 0.32, "ends": 0.0},
           "sr_flip": {"contour": 1.0, "ends": 1.0}}


def terms_for(name, z, flips, gate=None):
    """Channel llr terms for a set, cached in runs/physical/terms/<set>[_gate<px>].npz."""
    fam = FAMILY[name]
    cache = OUT / "terms" / (f"{name}.npz" if gate is None else f"{name}_gate{gate}.npz")
    if cache.exists():
        t = dict(np.load(cache))
        return {"contour": t["contour"].astype(np.float64),
                "ends": (t["end_row"][:, None] + t["end_col"][None, :]) if "end_row" in t else None}
    cal = json.loads((OUT / f"calib_{fam}.json").read_text())
    f = views(feats(name), flips)
    assert [str(x) for x in f["ids"]] == [str(x) for x in np.repeat(z["ids"], 2 if flips else 1)]
    out = {"contour": contour_llr(f, cal["contour"], flips, gate).astype(np.float32)}
    if "ends" in cal:
        out["end_row"], out["end_col"] = [x.astype(np.float32) for x in ends_llr(f, cal["ends"])]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return terms_for(name, z, flips, gate)


def top1_by_kind(L, ids, gt, flips, name):
    from strip.shredder import cut_kind
    I, J, K = positives(gt, ids, flips, kinds=True)
    p = ROOT / SETS[name][0] / "cuts.json"
    if not p.exists():                   # real benchmarks: approximate kinds (real_cut_kinds.py)
        p = OUT / f"cutkinds_{name}.json"
    cuts = json.loads(p.read_text()) if p.exists() else {}
    kinds = np.array(["gap" if k == "gap" else cut_kind(cuts[a]["bottom_ink"]) if a in cuts else "all"
                      for a, b, k in K])
    if flips:                     # count each join once: its upright direction (even entries)
        I, J, kinds = I[::2], J[::2], kinds[::2]
    L = np.where(np.isfinite(L), L, -1e4).copy()
    np.fill_diagonal(L, -np.inf)
    if flips:
        q = np.arange(len(L))
        L[q, q ^ 1] = -np.inf
    hit = L[I].argmax(1) == J
    out = {"all": [int(len(hit)), round(float(hit.mean()), 4)]}
    for k in sorted(set(kinds) - {"all"}):
        out[k] = [int((kinds == k).sum()), round(float(hit[kinds == k].mean()), 4)]
    page = np.array([gt.pieces[a].page_id for a, b, k in (K[::2] if flips else K)])
    per_page = {p: float(hit[page == p].mean()) for p in sorted(set(page))}
    return out, per_page


def paired(a, b):
    d = np.asarray(b) - np.asarray(a)
    boot = np.random.default_rng(0).choice(d, (5000, len(d))).mean(1)
    nz = d[d != 0]
    return {"gain": round(100 * float(d.mean()), 3),
            "gain_ci95": [round(100 * float(np.percentile(boot, q)), 3) for q in (2.5, 97.5)],
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "same": int((d == 0).sum()),
            "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) > 5 else None}


def page_subset(gt, n):
    if not n or n >= len(gt.pages):
        return gt
    from strip.contract import GroundTruth as G
    keep = sorted(gt.pages)[:: max(1, len(gt.pages) // n)][:n]
    return G(gt.version, gt.pieces, {k: gt.pages[k] for k in keep}, gt.missing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--variants", nargs="+", default=["edge", "edge+contour", "edge+ends", "edge+contour+ends"])
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--pages", type=int, default=0, help="single-page runs on every k-th page only (dev speed)")
    ap.add_argument("--save-npz", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--gate", type=float, default=None,
                    help="contour amplitude gate in px (post hoc, added after the D1 run; see README)")
    a = ap.parse_args()
    name = a.set
    z = baseline(name)
    flips = bool(z["flips"])
    ids = [str(x) for x in z["ids"]]
    gt = GroundTruth.load(ROOT / SETS[name][0] / "ground_truth.json")
    T = terms_for(name, z, flips, a.gate)
    w = WEIGHTS[FAMILY[name]]
    res = {"set": name, "dataset": SETS[name][0], "baseline": SETS[name][1], "role": SETS[name][2],
           "weights": w, "contour_gate_px": a.gate, "variants": {}}
    base_pages = None
    for v in a.variants:
        parts = [p.split("*") for p in v.split("+")[1:]]          # "contour*0.3": explicit weight
        if any(T.get(p[0]) is None for p in parts):
            continue
        zz = combine(z, [T[p[0]] for p in parts], [float(p[1]) if len(p) > 1 else w[p[0]] for p in parts])
        L = zz["L"].astype(np.float64)
        t0 = time.time()
        tk, top1_pages = top1_by_kind(L, ids, gt, flips, name)
        r = {"top1_by_cut": tk}
        gsub = page_subset(gt, a.pages)
        if flips:
            fe = bench.flips_eval(L, ids, gsub, a.mixed)
            r["single"] = fe["single_gtsp"]
            per = fe["per_page"]
            if "mixed_gtsp" in fe:
                r["mixed"] = fe["mixed_gtsp"]
        else:
            s = bench.single(L, ids, gsub, "tsp")
            per = s.pop("per_page")
            r["single"] = s
            r["standalone"] = {k: v for k, v in bench.standalone(L, ids, gt).items() if k in ("same1", "all1", "sinkhorn_all1")}
            if a.mixed:
                mx = bench.mixed(L, ids, gt)
                r["mixed"] = {"neighbor_accuracy": mx.get("neighbor_accuracy"),
                              "review_99": mx["review"]["review_for_0.99"],
                              "review_999": mx["review"]["review_for_0.999"]}
        cr = bench.calibration_report(np.where(np.isfinite(L), L, -1e4), ids, gt) if not flips else None
        if cr:
            r["ece_top5"] = cr["top5_per_row"]["ece"]
            r["ece_all"] = cr["all_pairs"]["ece"]
        r["per_page"] = per
        r["top1_per_page"] = list(top1_pages.values())
        if v == "edge":
            base_pages, base_top1 = per, r["top1_per_page"]
        elif base_pages is not None:
            r["paired_vs_edge"] = paired(base_pages, per)
            r["paired_top1_vs_edge"] = paired(base_top1, r["top1_per_page"])
        r["seconds"] = round(time.time() - t0, 1)
        res["variants"][v] = r
        if a.save_npz:
            (OUT / "compat").mkdir(exist_ok=True)
            np.savez(OUT / "compat" / f"{name}_{v.replace('+', '_')}.npz", **zz,
                     S_pair=np.full(L.shape, np.nan, np.float32) if not flips else np.zeros(1, np.float32))
        print(v, json.dumps({k: x for k, x in r.items() if k not in ("per_page", "top1_per_page")}), flush=True)
    (OUT / f"eval_{name}{a.tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

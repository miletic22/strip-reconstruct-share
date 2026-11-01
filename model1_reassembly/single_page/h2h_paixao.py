"""Paired per-page head-to-head: our EdgeNet + LKH vs Paixao et al. (CVPR 2020, SIBGRAPI 2018).

    uv run python model1_reassembly/single_page/h2h_paixao.py ours     # our per-page accuracies, seeds 0-2 (recalibrated)
    uv run python model1_reassembly/single_page/h2h_paixao.py lkh      # their CVPR20 matrices ordered by our LKH
    uv run python model1_reassembly/single_page/h2h_paixao.py stats    # paired statistics -> runs/h2h/h2h.json

Inputs (read only):
  runs/deep/s{seed}tta/<set>_raw.npz + calibration.json         our raw scores and calibration
  runs/h2h/out/cvpr20_<set>.{json,npz}                           model1_reassembly/single_page/h2h_paixao_run.py output
  runs/h2h/ext/deeprec-cvpr20/results/{proposed,sib18}/D?.json   their released per-document results
Accuracy everywhere is the share of the n-1 adjacencies of a page's order that are true
neighbours over the non-blank strips (strip.benchmark.order_accuracy), which equals
docrec.metrics.accuracy for a single page; `stats` re-checks that on their solutions.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
H2H = ROOT / "runs/h2h"
OUT = H2H / "out"
EXT = H2H / "ext/deeprec-cvpr20/results"
SETS = {"s_marques": ROOT / "data/s_marques", "s_isri_ocr": ROOT / "data/s_isri_ocr",
        "s_cdip": ROOT / "data/s_cdip", "sr_test_4mm": ROOT / "runs/deep/sr_test_4mm"}
ROLE = {"s_marques": "D1, held-out test", "s_isri_ocr": "D2, held-out test",
        "s_cdip": "D3, our development set", "sr_test_4mm": "simulated Serbian test (59 pages)"}
PUBLISHED_FILES = {   # their released per-document results (the published tables' runs)
    "s_marques": {"cvpr20": "proposed/D1_0.2_1000_32x64_128_fire3_1.0_0.1_3.json", "sib18": "sib18/D1-10.json"},
    "s_isri_ocr": {"cvpr20": "proposed/D2_0.2_1000_32x64_128_fire3_1.0_0.1_3.json", "sib18": "sib18/D2-10.json"},
}
PUBLISHED_MEANS = {"s_marques": {"cvpr20": 93.14, "sib18": 96.78}, "s_isri_ocr": {"cvpr20": 95.39, "sib18": 94.78}}


def gt_of(name):
    from strip.contract import GroundTruth
    return GroundTruth.load(SETS[name] / "ground_truth.json")


def eval_tsp(gt, ids, L) -> dict:
    """Exactly bench.single(..., 'tsp'), keeping page ids."""
    from strip.global_solve import Compat, Settings, single_page_eval
    Lf = np.where(np.isfinite(L), L, -1e4)
    r = single_page_eval(gt, ids, Compat.from_dense(Lf, False), Settings(method="tsp", time_limit=5.0))
    return {"mean": r["mean"], "sd": r["sd"], "per_page": r["per_page"]}


# ----------------------------------------------------------------------------- ours

def ours(seeds, sets) -> None:
    from strip.deep.bench import variants
    from strip.deep.compat import recalibrate
    OUT.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        d = ROOT / f"runs/deep/s{s}tta"
        for name in sets:
            with tempfile.TemporaryDirectory() as tmp:
                cal = Path(tmp) / f"{name}.npz"
                recalibrate(d / f"{name}_raw.npz", cal, d / "calibration.json")
                z = np.load(cal)
                ids = [str(x) for x in z["ids"]]
                (vname, L), = [(k, v) for k, v in variants(z).items()]
                r = eval_tsp(gt_of(name), ids, L)
            r["variant"] = vname
            (OUT / f"ours_s{s}_{name}.json").write_text(json.dumps(r, indent=1))
            print(f"ours s{s} {name}: {100 * r['mean']:.2f} ± {100 * r['sd']:.2f} ({len(r['per_page'])} pages)", flush=True)


# ----------------------------------------------------------------------------- their score, our solver

def lkh(sets) -> None:
    for name in sets:
        f = OUT / f"cvpr20_{name}.npz"
        if not f.exists():
            print(f"skip {name}: no {f}")
            continue
        z = np.load(f)
        pages = [str(p) for p in z["pages"]]
        ids, blocks = [], []
        for k, _ in enumerate(pages):
            D = z[f"D{k}"].astype(np.float64)
            off = ~np.eye(len(D), dtype=bool)
            lo, hi = D[off].min(), np.percentile(D[off], 99)
            # per-page positive affine map of -D to a ~40 log-odds window: the optimal
            # open path is unchanged (every path has n-1 arcs), LKH's integer costs keep resolution
            blocks.append(-(D - lo) / max(hi - lo, 1e-9) * 40.0)
            ids += [str(x) for x in z[f"ids{k}"]]
        n = len(ids)
        L = np.full((n, n), -1e4)
        o = 0
        for B in blocks:
            m = len(B)
            L[o:o + m, o:o + m] = B
            o += m
        np.fill_diagonal(L, -np.inf)
        r = eval_tsp(gt_of(name), ids, L)
        (OUT / f"cvpr20_lkh_{name}.json").write_text(json.dumps(r, indent=1))
        print(f"cvpr20 score + our LKH {name}: {100 * r['mean']:.2f} ± {100 * r['sd']:.2f}", flush=True)


# ----------------------------------------------------------------------------- stats

def published_per_page(name, method) -> tuple[dict, float]:
    """Their released per-document accuracies keyed by our page id; also the largest
    |their accuracy - our order_accuracy on their solution| (metric check)."""
    from strip.benchmark import page_instances, order_accuracy
    truth = page_instances(gt_of(name))
    data = json.loads((EXT / PUBLISHED_FILES[name][method]).read_text())["data"]
    out, dev = {}, 0.0
    for x in data:
        pid = x["doc"].split("/")[-1] + "/p0"
        t = truth[pid]
        assert len(t) == len(x["init_perm"]), pid
        order = [t[x["init_perm"][k]] for k in x["solution"]]
        dev = max(dev, abs(order_accuracy(order, t) - x["accuracy"]))
        out[pid] = x["accuracy"]
    return out, dev


def rotations(orders: dict, name) -> dict:
    """Pages whose order is the true cycle cut at the wrong place (every strip followed by its
    true successor except one wrap-around join last -> first): one adjacency lost each."""
    from strip.benchmark import page_instances
    truth = page_instances(gt_of(name))
    rot = [p for p, o in orders.items() if o != truth[p] and
           all(truth[p][(truth[p].index(a) + 1) % len(o)] == b for a, b in zip(o, o[1:]))]
    lost = sum(1 / (len(orders[p]) - 1) for p in rot) / len(orders) * 100
    return {"pages": len(rot), "of": len(orders), "points_lost": round(lost, 2)}


def their_orders(name, method) -> dict:
    from strip.benchmark import page_instances
    truth = page_instances(gt_of(name))
    data = json.loads((EXT / PUBLISHED_FILES[name][method]).read_text())["data"]
    return {x["doc"].split("/")[-1] + "/p0": [truth[x["doc"].split("/")[-1] + "/p0"][x["init_perm"][k]]
                                             for k in x["solution"]] for x in data}


def paired(a: dict, b: dict, rng_seed=0) -> dict:
    """a - b per page (accuracy points), over the pages both have."""
    from scipy import stats
    keys = sorted(set(a) & set(b))
    x = np.array([a[k] for k in keys]) * 100
    y = np.array([b[k] for k in keys]) * 100
    d = x - y
    n = len(d)
    boot = np.random.default_rng(rng_seed).choice(d, (20000, n)).mean(1)
    nz = d[d != 0]
    w = stats.wilcoxon(d, zero_method="wilcox") if len(nz) else None
    wp = stats.wilcoxon(d, zero_method="pratt") if len(nz) else None
    sign = stats.binomtest(int((d > 0).sum()), len(nz)).pvalue if len(nz) else 1.0
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    return {
        "n_pages": n, "mean_a": round(float(x.mean()), 2), "mean_b": round(float(y.mean()), 2),
        "mean_diff": round(float(d.mean()), 3), "median_diff": round(float(np.median(d)), 3),
        "boot95_ci": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        "wilcoxon_p": None if w is None else float(w.pvalue),
        "wilcoxon_pratt_p": None if wp is None else float(wp.pvalue),
        "sign_test_p": float(sign),
        "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "same": int((d == 0).sum()),
        "sd_diff": round(sd, 3),
        # paired-t normal approximation, alpha 0.05 two-sided, power 0.8: (1.96 + 0.84) sd / sqrt(n)
        "mde_80": round(2.8 * sd / np.sqrt(n), 3) if n > 1 else None,
    }


def load_pp(path: Path) -> dict | None:
    return json.loads(path.read_text())["per_page"] if path.exists() else None


def stats_(sets, seeds) -> dict:
    res = {"what": "paired per-page comparison, ours minus theirs, accuracy in points (0-100)",
           "accuracy": "share of a page's n-1 adjacencies that are true neighbours over the non-blank strips "
                       "(strip.benchmark.order_accuracy == docrec.metrics.accuracy for one page)",
           "ours": "EdgeNet (seed s, TTA) recalibrated with runs/deep/s{s}tta/calibration.json, global_solve LKH "
                   "(Settings(method='tsp', time_limit=5.0)), each page alone, strips upright",
           "theirs_rerun": "deeprec-cvpr20 released model cdip_0.2_1000_32x64_128_fire3_1.0_0.1, vshift 3, input "
                           "3000x64 (their experiment1.sh), exact optimum of their Concorde ATSP instance (HiGHS)",
           "theirs_lkh": "their CVPR20 dissimilarities, ordered by our LKH (solver held equal)",
           "stats": "bootstrap 20000 resamples of pages; Wilcoxon signed-rank (zeros dropped; Pratt also given); "
                    "sign test over non-tied pages; mde_80 = smallest mean difference detectable with 80% power "
                    "at alpha 0.05 (paired normal approx., using the observed sd of differences)",
           "sets": {}}
    for name in sets:
        S = res["sets"][name] = {"role": ROLE[name], "comparisons": {}, "means": {}}
        o = {s: load_pp(OUT / f"ours_s{s}_{name}.json") for s in seeds}
        o = {s: v for s, v in o.items() if v is not None}
        if not o:
            continue
        o3 = {k: float(np.mean([o[s][k] for s in o])) for k in o[min(o)]}
        for s, v in o.items():
            S["means"][f"ours_s{s}"] = round(100 * float(np.mean(list(v.values()))), 2)
        sm = [S["means"][f"ours_s{s}"] for s in o]
        S["means"]["ours_3seed"] = {"mean": round(float(np.mean(sm)), 2),
                                    "sd": round(float(np.std(sm, ddof=1)), 2) if len(sm) > 1 else None}
        theirs = {}
        if name in PUBLISHED_FILES:
            for m in ("cvpr20", "sib18"):
                pp, dev = published_per_page(name, m)
                theirs[f"{m}_published"] = pp
                S["means"][f"{m}_published_paper"] = PUBLISHED_MEANS[name][m]
                S["means"][f"{m}_published_files"] = round(100 * float(np.mean(list(pp.values()))), 2)
                S.setdefault("wraparound_pages", {})[f"{m}_published"] = rotations(their_orders(name, m), name)
                S[f"metric_check_{m}"] = {"max_abs_diff_our_metric_vs_theirs": dev, "n_pages": len(pp)}
        rr = OUT / f"cvpr20_{name}.json"
        if rr.exists():
            r = json.loads(rr.read_text())
            theirs["cvpr20_rerun"] = {p: v["accuracy"] for p, v in r["pages"].items()}
            S["means"]["cvpr20_rerun"] = round(100 * r["mean"], 2)
            from strip.benchmark import page_instances, order_accuracy
            truth = page_instances(gt_of(name))
            S.setdefault("wraparound_pages", {})["cvpr20_rerun"] = rotations(
                {p: v["order"] for p, v in r["pages"].items()}, name)
            S["metric_check_rerun"] = max(abs(order_accuracy(v["order"], truth[p]) - v["accuracy"])
                                          for p, v in r["pages"].items())
        lk = load_pp(OUT / f"cvpr20_lkh_{name}.json")
        if lk:
            theirs["cvpr20_score_our_lkh"] = lk
            S["means"]["cvpr20_score_our_lkh"] = round(100 * float(np.mean(list(lk.values()))), 2)
        wr = OUT / f"cvpr20wrap_{name}.json"
        if wr.exists():
            S["means"]["cvpr20_rerun_their_wrapper_exact_stsp"] = round(100 * json.loads(wr.read_text())["mean"], 2)
        fc = OUT / f"cvpr20_{name}_fromcontract.json"
        if fc.exists():
            S["means"]["cvpr20_rerun_from_contract_pieces"] = round(100 * json.loads(fc.read_text())["mean"], 2)
        for tname, t in theirs.items():
            c = S["comparisons"][tname] = {}
            for s, v in o.items():
                c[f"ours_s{s}"] = paired(v, t)
            if len(o) > 1:
                c["ours_3seed_page_mean"] = paired(o3, t)
        S["seed_stability"] = {f"s{a}_vs_s{b}": paired(o[a], o[b]) for a in o for b in o if a < b}
    ad = {"note": "their method on our contract pieces converted back to their layout (h2h_paixao_run.py adapt): "
                  "rotate back, mask = not blue backing, eroded by --erode px (1 px chosen on D3 = dev set: "
                  "e0 lets the JPEG-blended blue fringe binarise as ink), short strips padded to 3000 rows",
          "s_cdip_raw_files": None, "s_cdip_contract_by_erosion": {}, "s_isri_ocr_raw_files": None,
          "s_isri_ocr_contract_e1": None, "sr_test_4mm_by_erosion": {}}
    def m(f):
        return round(100 * json.loads(f.read_text())["mean"], 2) if f.exists() else None
    ad["s_cdip_raw_files"] = m(OUT / "cvpr20_s_cdip.json")
    ad["s_isri_ocr_raw_files"] = m(OUT / "cvpr20_s_isri_ocr.json")
    ad["s_isri_ocr_contract_e1"] = m(OUT / "cvpr20_s_isri_ocr_fromcontract.json")
    for e in range(5):
        if (OUT / f"adaptcheck_s_cdip_e{e}.json").exists():
            ad["s_cdip_contract_by_erosion"][f"e{e}"] = m(OUT / f"adaptcheck_s_cdip_e{e}.json")
        f = OUT / ("cvpr20_sr_test_4mm.json" if e == 1 else f"sens_sr_test_4mm_e{e}.json")
        if f.exists():
            ad["sr_test_4mm_by_erosion"][f"e{e}"] = m(f)
    res["adapter_checks"] = ad
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ours", "lkh", "stats"])
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    if a.cmd == "ours":
        ours(a.seeds, a.sets)
    elif a.cmd == "lkh":
        lkh(a.sets)
    else:
        res = stats_(a.sets, a.seeds)
        (H2H / "h2h.json").write_text(json.dumps(res, indent=1))
        for name, S in res["sets"].items():
            print(f"\n== {name} ({S['role']})  means: {json.dumps(S['means'])}")
            for t, c in S["comparisons"].items():
                for k in ("ours_s0", "ours_3seed_page_mean"):
                    if k in c:
                        p = c[k]
                        print(f"  {k:22s} vs {t:22s} n={p['n_pages']:3d} diff {p['mean_diff']:+.2f} "
                              f"CI {p['boot95_ci']} W p={p['wilcoxon_p']} +{p['better']}/-{p['worse']}/={p['same']} "
                              f"mde80 {p['mde_80']}")


if __name__ == "__main__":
    main()

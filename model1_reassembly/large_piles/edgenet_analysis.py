"""Statistical comparison of EdgeNet v1 and r2 on the dev data (docs/robustness_edgenet_analysis.md).

    uv run python model1_reassembly/large_piles/edgenet_analysis.py <out.json>

Inputs are the same as edgenet_compare.py: runs/robust/edgecmp/<model>/<pile>_sparse.npz and
runs/robust/edgenet/<model>/bench_s_cdip.json for v1_s{0,1,2} and r2_s{0,1,2}. Dev data only.

Dev piles: for every view with a true successor, a hit is the true successor ranked first in
the strip.scale shortlist. Per arm the hit is averaged over its three seeds, so a view scores
0, 1/3, 2/3 or 1. Differences r2 - v1 are paired by view; confidence intervals come from a
bootstrap over pages (views of one page are not independent). Also: McNemar on seed 0 against
seed 0, top-5 and reciprocal rank, inked and blank strips, the gap between the best and worst
normal pile per arm, and the calibration of the top candidate's probability at pile scale.
S-CDIP: per-page single-page accuracy (TSP solver), paired by page, Wilcoxon signed-rank test
and a bootstrap over pages. D1 (S-MARQUES) and D2 (S-ISRI-OCR) the same way, when their bench files
exist; they were measured after the choice, for the report only."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st

RUNS, DATA = Path("runs/robust"), Path("data/sr_robust")
NORMAL = ["dev_n1", "dev_n2", "dev_n3", "dev_nmulti"]
SIDEWAYS = ["dev_s1", "dev_s2", "dev_s3", "dev_smulti"]
ARMS = {"v1": [f"v1_s{s}" for s in range(3)], "r2": [f"r2_s{s}" for s in range(3)]}
BLANK_INK = 0.002
B = 10_000
rng = np.random.default_rng(0)


def views(pile: Path, z: dict):
    """Per view with a true successor: rank of that successor in the shortlist (inf if absent),
    calibrated log-odds of the top candidate, page id, inked."""
    gt = json.loads((pile / "ground_truth.json").read_text())
    pieces = gt["pieces"]
    ids = [str(x) for x in z["ids"]]
    pos = {p: k for k, p in enumerate(ids)}
    up = lambda p: 2 * pos[p] + int(pieces[p]["flipped"])
    succ = {}
    for page in gt["pages"].values():
        s = [x for x in page["strip_ids"] if x is not None]
        for a, b in zip(s, s[1:]):
            succ[up(a)] = up(b)
            succ[up(b) ^ 1] = up(a) ^ 1
    rows = np.array(sorted(succ))
    idx, val = z["idx"][rows], z["val"][rows]
    true = np.array([succ[r] for r in rows])
    hit = (idx == true[:, None]) & np.isfinite(val)
    rank = np.where(hit.any(1), hit.argmax(1) + 1, np.inf)
    page = np.array([pieces[ids[r // 2]]["page_id"] for r in rows])
    inked = np.array([pieces[ids[r // 2]]["ink_fraction"] >= BLANK_INK for r in rows])
    return rows, rank, val[:, 0], page, inked


def boot_pages(diff: np.ndarray, page: np.ndarray) -> list[float]:
    """95% CI of mean(diff) with pages resampled."""
    u, inv = np.unique(page, return_inverse=True)
    s, n = np.bincount(inv, diff), np.bincount(inv)
    draw = rng.integers(0, len(u), (B, len(u)))
    m = s[draw].sum(1) / n[draw].sum(1)
    return [round(float(x), 4) for x in np.percentile(m, [2.5, 97.5])]


def pile_block(pile: str) -> dict:
    per = {}
    for arm, models in ARMS.items():
        got = []
        for m in models:
            z = dict(np.load(RUNS / "edgecmp" / m / f"{pile}_sparse.npz"))
            got.append(views(DATA / pile, z))
        rows = got[0][0]
        assert all((g[0] == rows).all() for g in got)
        per[arm] = {"rank": np.stack([g[1] for g in got]), "top": np.stack([g[2] for g in got]),
                    "page": got[0][3], "inked": got[0][4], "rows": rows}
    assert (per["v1"]["rows"] == per["r2"]["rows"]).all()
    page, inked = per["v1"]["page"], per["v1"]["inked"]
    h = {a: (per[a]["rank"] == 1).astype(float) for a in ARMS}         # seeds x views
    out = {"views": int(len(page)), "pages": int(len(set(page))), "blank_share": round(float((~inked).mean()), 4)}
    for a in ARMS:
        r = per[a]["rank"]
        p = 1 / (1 + np.exp(-per[a]["top"]))
        out[a] = {"top1_per_seed": [round(float(x), 4) for x in h[a].mean(1)],
                  "top1": round(float(h[a].mean()), 4),
                  "top5": round(float((r <= 5).mean()), 4),
                  "mrr": round(float(np.where(np.isfinite(r), 1 / r, 0).mean()), 4),
                  "recall": round(float(np.isfinite(r).mean()), 4),
                  "top1_inked": round(float(h[a][:, inked].mean()), 4),
                  "top1_blank": round(float(h[a][:, ~inked].mean()), 4) if (~inked).any() else None,
                  "all_seeds_agree": round(float(((h[a].sum(0) == 0) | (h[a].sum(0) == 3)).mean()), 4),
                  # calibration of the top candidate's probability (edge calibration, page scale)
                  "top_prob_mean": round(float(p[np.isfinite(p)].mean()), 4),
                  "top_prob_ece": ece(p.ravel(), (r == 1).ravel())}
    d = h["r2"].mean(0) - h["v1"].mean(0)
    out["delta_top1"] = round(float(d.mean()), 4)
    out["delta_top1_ci95_pages"] = boot_pages(d, page)
    for part, mask in (("inked", inked), ("blank", ~inked)):
        if mask.any():
            out[f"delta_top1_{part}"] = round(float(d[mask].mean()), 4)
    a, b = h["v1"][0].astype(bool), h["r2"][0].astype(bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    out["mcnemar_seed0"] = {"r2_only": n01, "v1_only": n10,
                            "p": float(st.binomtest(n01, n01 + n10).pvalue) if n01 + n10 else 1.0}
    pg = {}
    for p_, dd in zip(page, d):
        pg.setdefault(p_, []).append(dd)
    pm = np.array([np.mean(v) for v in pg.values()])
    out["pages_r2_better"], out["pages_v1_better"] = int((pm > 0).sum()), int((pm < 0).sum())
    out["_page_delta"] = {k: float(np.mean(v)) for k, v in pg.items()}
    out["_page_top1"] = {a: _page_mean(h[a].mean(0), page) for a in ARMS}
    return out


def _page_mean(x, page):
    acc = {}
    for p_, v in zip(page, x):
        acc.setdefault(p_, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    ok = np.isfinite(p)
    p, y = p[ok], y[ok]
    b = np.minimum((p * bins).astype(int), bins - 1)
    return round(float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean()
                           for k in range(bins) if (b == k).any())), 4)


def single_page(name: str = "s_cdip") -> dict:
    """Per-page single-page accuracy (TSP) of one real-shred set, paired by page."""
    pp, same1, cal = {}, {}, {}
    for arm, models in ARMS.items():
        rows = [next(iter(json.loads((RUNS / "edgenet" / m / f"bench_{name}.json").read_text())["rows"].values()))
                for m in models]
        pp[arm] = np.array([r["single_tsp"]["per_page"] for r in rows])
        same1[arm] = [round(r["standalone"]["same1"], 4) for r in rows]
        cal[arm] = [round(r["calibration"]["top5_per_row"]["ece"], 4) for r in rows]
    d = pp["r2"].mean(0) - pp["v1"].mean(0)
    draw = rng.integers(0, len(d), (B, len(d)))
    out = {"pages": int(len(d))}
    for arm in ARMS:
        out[arm] = {"single_tsp_per_seed": [round(100 * float(x), 2) for x in pp[arm].mean(1)],
                    "single_tsp": round(100 * float(pp[arm].mean()), 2),
                    "perfect_pages_per_seed": [int((x == 1).sum()) for x in pp[arm]],
                    "worst_decile_mean": round(100 * float(np.sort(pp[arm].mean(0))[:len(d) // 10].mean()), 2),
                    "same1_per_seed": same1[arm], "top5_ece_per_seed": cal[arm]}
    out["delta_points"] = round(100 * float(d.mean()), 2)
    out["delta_ci95_pages"] = [round(100 * float(x), 2) for x in np.percentile(d[draw].mean(1), [2.5, 97.5])]
    out["wilcoxon_p"] = float(st.wilcoxon(d[d != 0]).pvalue)
    out["pages_r2_better"], out["pages_v1_better"], out["pages_tied"] = \
        int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
    v1m = pp["v1"].mean(0)
    hard = v1m < np.median(v1m)
    out["delta_points_hard_half"] = round(100 * float(d[hard].mean()), 2)
    out["delta_points_easy_half"] = round(100 * float(d[~hard].mean()), 2)
    return out


def seeds_test(a: list, b: list) -> dict:
    t = st.ttest_ind(b, a, equal_var=False)
    return {"welch_t": round(float(t.statistic), 2), "p": float(t.pvalue),
            "min_r2_minus_max_v1": round(min(b) - max(a), 4)}


def main() -> None:
    out = Path(sys.argv[1])
    res = {"piles": {}}
    for pile in NORMAL + SIDEWAYS:
        if all((RUNS / "edgecmp" / m / f"{pile}_sparse.npz").exists() for ms in ARMS.values() for m in ms):
            res["piles"][pile] = pile_block(pile)
            print(pile, {k: v for k, v in res["piles"][pile].items() if not k.startswith("_")}, flush=True)
    res["cdip"] = single_page("s_cdip")
    # D1, D2: measured after the EdgeNet choice, report only (robustness_frozen.md)
    pub = json.loads(Path("model1_reassembly/results/seeds_summary.json").read_text())["sets"]
    for name in ("s_marques", "s_isri_ocr"):
        if all((RUNS / "edgenet" / m / f"bench_{name}.json").exists() for ms in ARMS.values() for m in ms):
            res[name] = single_page(name)
            res[name]["v1_as_published"] = round(pub[name]["across_seeds"]["single_tsp_mean"]["mean"], 2)
            res[name]["seed_test"] = seeds_test(res[name]["v1"]["single_tsp_per_seed"], res[name]["r2"]["single_tsp_per_seed"])
    nm = [p for p in NORMAL if p in res["piles"]]
    if len(nm) == len(NORMAL):
        per = {a: [float(np.mean([res["piles"][p][a]["top1_per_seed"][s] for p in nm])) for s in range(3)]
               for a in ARMS}
        res["normal_mean"] = {a: [round(x, 4) for x in per[a]] for a in ARMS} | {"test": seeds_test(per["v1"], per["r2"])}
        res["robustness_gap"] = {a: round(max(res["piles"][p][a]["top1"] for p in nm)
                                          - min(res["piles"][p][a]["top1"] for p in nm), 4) for a in ARMS}
        # same page under different profiles: per-page spread of top-1 across dev_n1..n3
        sp = {}
        for a in ARMS:
            pages = set.intersection(*(set(res["piles"][p]["_page_top1"][a]) for p in NORMAL[:3]))
            sp[a] = round(float(np.mean([np.std([res["piles"][p]["_page_top1"][a][q] for p in NORMAL[:3]])
                                         for q in pages])), 4)
            sp["pages_in_all_three"] = len(pages)
        res["page_spread_across_profiles"] = sp
    res["cdip_seed_test"] = seeds_test(res["cdip"]["v1"]["single_tsp_per_seed"], res["cdip"]["r2"]["single_tsp_per_seed"])
    for p in res["piles"].values():
        for k in [k for k in p if k.startswith("_")]:
            del p[k]
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "piles"}, indent=1))


if __name__ == "__main__":
    main()

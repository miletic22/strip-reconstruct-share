"""Further analyses of the fresh blind test, asked for in review (docs/fresh_docs_results.md, "Review analyses").

    uv run python model1_reassembly/fresh_docs/review_analyses.py data/sr_fresh data/sr_fresh_pdfs/sources.json \
        model1_reassembly/results/fresh_docs_review.json

All from the existing solutions and answer keys; nothing is re-run. Per setting:
  calibration   ECE (15 equal-width bins), Brier score and reliability bins of the join probabilities the
                heap pipeline reports, over the joins it makes; the same for joins with a blank edge
                (either edge not "text" in the answer key) and for joins between two inked edges
  misleading    share of wrong joins given probability >= 0.99, and the largest such probability
  review        the 99% / 99.9% review shares per heap (a person reviews one heap), median and range
  intervals     precision and found with a two-level bootstrap: heaps resampled within the setting,
                then documents within each drawn heap (2,000 draws)
  inked         precision and found on joins and true joins between two inked edges
  strict        precision when a join must also have the right direction and orientation: the solver's
                turn of each strip, combined with the answer key's, must leave both strips upright
                (then j must follow i) or both turned (then i must follow j)
  feed          precision of the joins made in the normal and in the sideways part of the heap
Overall: the same two-level bootstrap over all settings; the mean over the six random profiles with an
interval from resampling profiles; script within the National Assembly (document bootstrap)."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from strip.global_solve import review_budget, review_order  # noqa: E402

SETTINGS = ["low", "tuned", "high", "n1", "n2", "n3", "m0", "m1", "m2"]
RANDOM = ["n1", "n2", "n3", "m0", "m1", "m2"]
BOOT = 2000


def load_heap(root: Path, s: str, h: str) -> dict:
    g = json.loads((root / "answers" / s / h / "ground_truth.json").read_text())
    piece = g["pieces"]
    truth = []
    for page in g["pages"].values():
        ids = [x for x in page["strip_ids"] if x is not None]
        truth += list(zip(ids, ids[1:]))
    tset = set(truth)
    good = tset | {(b, a) for a, b in truth}
    joins, kinds, turned = [], [], set()
    for f in sorted((root / "model1" / s / h).glob(f"{h}_*_solution.json")):
        sol = json.loads(f.read_text())
        kind = f.name[len(h) + 1:-len("_solution.json")]
        joins += sol["joins"]
        kinds += [kind] * len(sol["joins"])
        turned |= set(sol.get("flipped", []))
    found = {(a, b) for a, b, _ in joins} | {(b, a) for a, b, _ in joins}
    doc = lambda p: piece[p]["doc_id"].rsplit("_p", 1)[0]
    inked = lambda p, side: piece[p][f"{side}_edge"] == "text"
    J = []
    for (a, b, c), k in zip(joins, kinds):
        up_a = piece[a]["flipped"] == (a in turned)                     # upright after the solver's turn
        up_b = piece[b]["flipped"] == (b in turned)
        strict = (up_a and up_b and (a, b) in tset) or (not up_a and not up_b and (b, a) in tset)
        # the edges that meet: a's bottom and b's top as the strips lie in the answer key, unless turned
        ea = "bottom" if up_a else "top"
        eb = "top" if up_b else "bottom"
        J.append({"ok": (a, b) in good, "p": c, "doc": doc(a), "strict": strict, "kind": k,
                  "blank": not (inked(a, ea) and inked(b, eb))})
    T = [{"found": (a, b) in found, "doc": doc(a), "inked": inked(a, "bottom") and inked(b, "top")} for a, b in truth]
    return {"J": J, "T": T}


def calib(J: list) -> dict:
    if not J:
        return {}
    p = np.array([j["p"] for j in J], float)
    y = np.array([j["ok"] for j in J], float)
    edges = np.linspace(0, 1, 16)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, 14)
    bins = [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int((b == i).sum()),
             "mean_p": float(p[b == i].mean()) if (b == i).any() else None,
             "precision": float(y[b == i].mean()) if (b == i).any() else None} for i in range(15)]
    ece = sum(x["n"] * abs(x["mean_p"] - x["precision"]) for x in bins if x["n"]) / len(p)
    wrong = p[y == 0]
    return {"n": len(p), "precision": float(y.mean()), "mean_p": float(p.mean()), "ece": float(ece),
            "brier": float(((p - y) ** 2).mean()), "bins": bins,
            "wrong_at_p99": float((wrong >= 0.99).mean()) if len(wrong) else 0.0,
            "max_wrong_p": float(wrong.max()) if len(wrong) else None}


def review(J: list) -> tuple[float, float]:
    ok = np.array([j["ok"] for j in J])
    p = np.array([j["p"] for j in J])
    o = review_order(p, p, "margin")
    return review_budget(o, ok, 0.99), review_budget(o, ok, 0.999)


def doc_counts(J: list, T: list) -> np.ndarray:
    c = defaultdict(lambda: [0, 0, 0, 0])
    for j in J:
        c[j["doc"]][0] += j["ok"]
        c[j["doc"]][1] += 1
    for t in T:
        c[t["doc"]][2] += t["found"]
        c[t["doc"]][3] += 1
    return np.array(list(c.values()), float)


def two_level(heaps: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """(BOOT, 4) sums of [right, joins, found, true] over heaps drawn with replacement, documents within."""
    out = np.zeros((BOOT, 4))
    for b in range(BOOT):
        for k in rng.integers(0, len(heaps), len(heaps)):
            A = heaps[k]
            out[b] += A[rng.integers(0, len(A), len(A))].sum(0)
    return out


def ci(S: np.ndarray, i: int, n: int) -> list[float]:
    return [float(v) for v in np.percentile(S[:, i] / S[:, n], [2.5, 97.5])]


def main():
    root, sources, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    src = json.loads(sources.read_text())
    pub = {m["doc"]: urlparse(m["source_url"]).netloc for m in src}
    script = {m["doc"]: m["script"] for m in src}
    rng = np.random.default_rng(0)
    res, every_heap, every_J, na = {}, [], [], defaultdict(lambda: np.zeros(4))
    profile_prec = {}
    for s in SETTINGS:
        H = [load_heap(root, s, f"heap{k}") for k in range(4)]
        J = [j for h in H for j in h["J"]]
        T = [t for h in H for t in h["T"]]
        every_J += J
        counts = [doc_counts(h["J"], h["T"]) for h in H]
        every_heap += counts
        S2 = two_level(counts, rng)
        tot = sum(c.sum(0) for c in counts)
        rv = [review(h["J"]) for h in H]
        ink_J = [j for j in J if not j["blank"]]
        ink_T = [t for t in T if t["inked"]]
        res[s] = {
            "calibration": calib(J), "calibration_blank_edge": calib([j for j in J if j["blank"]]),
            "calibration_inked": calib(ink_J),
            "blank_edge_share_of_joins": float(np.mean([j["blank"] for j in J])),
            "review_99_per_heap": [r[0] for r in rv], "review_999_per_heap": [r[1] for r in rv],
            "precision": float(tot[0] / tot[1]), "precision_ci_two_level": ci(S2, 0, 1),
            "found": float(tot[2] / tot[3]), "found_ci_two_level": ci(S2, 2, 3),
            "precision_per_heap": [float(c.sum(0)[0] / c.sum(0)[1]) for c in counts],
            "inked_precision": float(np.mean([j["ok"] for j in ink_J])),
            "inked_found": float(np.mean([t["found"] for t in ink_T])),
            "strict_precision": float(np.mean([j["strict"] for j in J])),
            "feed": {k: {"joins": sum(j["kind"] == k for j in J),
                         "precision": float(np.mean([j["ok"] for j in J if j["kind"] == k]))}
                     for k in sorted({j["kind"] for j in J})},
        }
        profile_prec[s] = res[s]["precision"]
        for h in H:                                   # script within the National Assembly, pooled over settings
            for j in h["J"]:
                if pub[j["doc"]] == "www.parlament.gov.rs":
                    na[(script[j["doc"]], j["doc"])] += [j["ok"], 1, 0, 0]
            for t in h["T"]:
                if pub[t["doc"]] == "www.parlament.gov.rs":
                    na[(script[t["doc"]], t["doc"])] += [0, 0, t["found"], 1]
        print(s, f"prec {res[s]['precision']:.3f} {res[s]['precision_ci_two_level']} ece {res[s]['calibration']['ece']:.3f}"
              f" blank {res[s]['calibration_blank_edge']['precision']:.3f} inked {res[s]['calibration_inked']['precision']:.3f}"
              f" strict {res[s]['strict_precision']:.3f}", flush=True)
    # overall: settings fixed, heaps then documents resampled within each setting
    S = np.zeros((BOOT, 4))
    for k in range(0, len(every_heap), 4):
        S += two_level(every_heap[k:k + 4], rng)
    tot = sum(c.sum(0) for c in every_heap)
    rp = np.array([profile_prec[s] for s in RANDOM])
    draws = rp[rng.integers(0, len(rp), (BOOT, len(rp)))].mean(1)
    scr = {}
    for sc in ("cyrillic", "latin"):
        A = np.array([v for (k, d), v in na.items() if k == sc])
        B = A[rng.integers(0, len(A), (BOOT, len(A)))].sum(1)
        scr[sc] = {"documents": len(A), "precision": float(A[:, 0].sum() / A[:, 1].sum()), "precision_ci": ci(B, 0, 1),
                   "found": float(A[:, 2].sum() / A[:, 3].sum()), "found_ci": ci(B, 2, 3)}
    overall = {"precision": float(tot[0] / tot[1]), "precision_ci_two_level": ci(S, 0, 1),
               "found": float(tot[2] / tot[3]), "found_ci_two_level": ci(S, 2, 3),
               "calibration": calib(every_J),
               "calibration_blank_edge": calib([j for j in every_J if j["blank"]]),
               "calibration_inked": calib([j for j in every_J if not j["blank"]]),
               "random_profiles_mean_precision": float(rp.mean()),
               "random_profiles_ci": [float(v) for v in np.percentile(draws, [2.5, 97.5])],
               "random_profiles_range": [float(rp.min()), float(rp.max())],
               "national_assembly_by_script": scr}
    out.write_text(json.dumps({"settings": res, "overall": overall}, indent=1))
    print("overall", {k: v for k, v in overall.items() if not isinstance(v, dict)})
    print("NA by script", scr)


if __name__ == "__main__":
    main()

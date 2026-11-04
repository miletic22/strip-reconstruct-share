"""Model 1 results on the fresh blind heaps (docs/fresh_docs_test.md), per setting, script and publisher.

    uv run python model1_reassembly/fresh_docs/report.py <fresh_root> <sources.json> [--json out.json]

Reads every scored heap (<fresh_root>/scores/<setting>/heap<k>.json), its solutions and its answer
key. A join counts for the script and publisher of the document of its upper strip; a true join for
those of its own document. Precision and review shares are over the joins pooled across a setting's
heaps; the review order is the solver's join confidence, most doubtful first (as solve_pile.score).

95% intervals resample whole documents (2,000 draws; joins of one document are not independent).

The 99.9% review share is near 100% when more than 0.1% of the joins are wrong among the most
confident ones; the last table describes the 50 most confident wrong joins of each setting."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from strip.global_solve import review_budget, review_order  # noqa: E402
from strip.shredder import SPREAD_KEYS  # noqa: E402

SETTINGS = ["low", "tuned", "high", "n1", "n2", "n3", "m0", "m1", "m2"]
PUBLISHER = {"www.parlament.gov.rs": "National Assembly", "www.ni.rs": "City of Niš",
             "www.kragujevac.rs": "City of Kragujevac", "www.aers.rs": "Energy Agency (AERS)"}


def heap_joins(root: Path, setting: str, heap: str, meta: dict) -> dict:
    g = json.loads((root / "answers" / setting / heap / "ground_truth.json").read_text())
    piece = g["pieces"]
    doc = lambda p: piece[p]["doc_id"]
    truth = []
    for page in g["pages"].values():
        s = [x for x in page["strip_ids"] if x is not None]
        truth += list(zip(s, s[1:]))
    good = set(truth) | {(b, a) for a, b in truth}
    joins = []
    for f in sorted((root / "model1" / setting / heap).glob(f"{heap}_*_solution.json")):
        joins += json.loads(f.read_text())["joins"]
    found = {(a, b) for a, b, _ in joins} | {(b, a) for a, b, _ in joins}
    return {"joins": [(a, b, c, (a, b) in good, doc(a), doc(b)) for a, b, c in joins],
            "truth": [((a, b) in found, doc(a)) for a, b in truth], "piece": piece,
            "route": json.loads((root / "scores" / setting / f"{heap}.json").read_text()).get("route")}


def measures(joins: list, truth: list) -> dict:
    if not joins:
        return {}
    ok = np.array([j[3] for j in joins])
    conf = np.array([j[2] for j in joins])
    o = review_order(conf, conf, "margin")
    return {"joins": len(ok), "precision": float(ok.mean()),
            "found": float(np.mean([t[0] for t in truth])) if truth else float("nan"),
            "review_99": review_budget(o, ok, 0.99), "review_999": review_budget(o, ok, 0.999)}


def doc_counts(J: list, T: list) -> dict:
    """document -> [right joins, joins, true joins found, true joins]"""
    c = defaultdict(lambda: [0, 0, 0, 0])
    for j in J:
        d = j[4].rsplit("_p", 1)[0]
        c[d][0] += j[3]
        c[d][1] += 1
    for t in T:
        d = t[1].rsplit("_p", 1)[0]
        c[d][2] += t[0]
        c[d][3] += 1
    return c


def doc_ci(c: dict, boot: int = 2000, seed: int = 0) -> dict:
    A = np.array(list(c.values()), float)
    S = A[np.random.default_rng(seed).integers(0, len(A), (boot, len(A)))].sum(1)
    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    return {"documents": len(A), "precision": float(A[:, 0].sum() / A[:, 1].sum()), "precision_ci": q(S[:, 0] / S[:, 1]),
            "found": float(A[:, 2].sum() / A[:, 3].sum()), "found_ci": q(S[:, 2] / S[:, 3])}


def main():
    root, sources = Path(sys.argv[1]), Path(sys.argv[2])
    src = json.loads(sources.read_text())
    meta = {Path(m["file"]).stem: {"script": m["script"], "publisher": PUBLISHER.get(urlparse(m["source_url"]).netloc,
                                                                                     urlparse(m["source_url"]).netloc)}
            for m in src}
    out, rows = {}, []
    every = defaultdict(lambda: [0, 0, 0, 0])
    for s in SETTINGS:
        heaps = sorted(p.stem for p in (root / "scores" / s).glob("heap*.json"))
        if not heaps:
            continue
        H = [heap_joins(root, s, h, meta) for h in heaps]
        J = [j for h in H for j in h["joins"]]
        T = [t for h in H for t in h["truth"]]
        dc = doc_counts(J, T)
        for d, v in dc.items():
            every[d] = [a + b for a, b in zip(every[d], v)]
        gp = json.loads((root / "answers" / s / heaps[0] / "generator_params.json").read_text())
        res = {"heaps": heaps, "all": measures(J, T), "ci": doc_ci(dc),
               "per_heap": {h: json.loads((root / "scores" / s / f"{h}.json").read_text())["combined"] for h in heaps},
               "strips": {h: len(x["piece"]) for h, x in zip(heaps, H)},
               "profile_factors": gp["profile"]["factors"],
               "sideways_share": [h["route"].get("sideways_share") for h in H if h["route"]],
               "feed": [h["route"].get("feed") for h in H if h["route"]]}
        for key in ("script", "publisher"):
            res[key] = {v: measures([j for j in J if meta[j[4]][key] == v], [t for t in T if meta[t[1]][key] == v])
                        for v in sorted({m[key] for m in meta.values()})}
        # the most confident wrong joins: what they join
        piece = {p: v for h in H for p, v in h["piece"].items()}
        wrong = sorted((j for j in J if not j[3]), key=lambda j: -j[2])[:50]
        blank = lambda p, side: piece[p][f"{side}_edge"] != "text"
        res["confident_wrong"] = {
            "n": len(wrong), "min_conf": float(wrong[-1][2]) if wrong else None,
            "same_document": sum(a == b for *_, a, b in wrong),
            "a_blank_edge": sum(blank(j[0], "bottom") or blank(j[1], "top") for j in wrong),
            "same_page_neighbour_skipped": sum(piece[j[0]]["page_id"] == piece[j[1]]["page_id"] for j in wrong),
            "edges": sorted({f'{piece[j[0]]["bottom_edge"]}/{piece[j[1]]["top_edge"]}' for j in wrong})}
        out[s] = res
    overall = doc_ci(every)
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(
            json.dumps({"settings": out, "all_settings": overall, "knobs": SPREAD_KEYS,
                        # the tuned setting is the base (every factor 1); the others are base x factor
                        "base_params": {k: json.loads((root / "answers/tuned/heap0/generator_params.json").read_text())[k]
                                        for k in SPREAD_KEYS}}, indent=1, ensure_ascii=False))
    pct = lambda x: "-" if x is None or x != x else f"{100 * x:.1f}%"
    print("| Setting | Heaps | Joins | Precision | Found | Review 99% | Review 99.9% | Routed sideways |")
    print("|---|---|---|---|---|---|---|---|")
    for s, r in out.items():
        a = r["all"]
        print(f"| {s} | {len(r['heaps'])} | {a['joins']} | {pct(a['precision'])} | {pct(a['found'])} | "
              f"{pct(a['review_99'])} | {pct(a['review_999'])} | {pct(float(np.mean(r['sideways_share'])))} |")
    print("\n95% intervals (documents resampled)\n")
    print("| Setting | Precision | Found |")
    print("|---|---|---|")
    iv = lambda c, k: f"{pct(c[k])} [{100 * c[k + '_ci'][0]:.1f}, {100 * c[k + '_ci'][1]:.1f}]"
    for s, r in [*out.items(), ("all settings", {"ci": overall})]:
        print(f"| {s} | {iv(r['ci'], 'precision')} | {iv(r['ci'], 'found')} |")
    for key in ("script", "publisher"):
        vals = sorted({v for r in out.values() for v in r[key]})
        print(f"\nPrecision / found by {key}\n")
        print("| Setting | " + " | ".join(vals) + " |")
        print("|---|" + "---|" * len(vals))
        for s, r in out.items():
            print(f"| {s} | " + " | ".join(f"{pct(r[key][v].get('precision'))} / {pct(r[key][v].get('found'))}"
                                           if r[key].get(v) else "-" for v in vals) + " |")
    print("\nThe 50 most confident wrong joins of each setting\n")
    print("| Setting | Lowest confidence among them | Same document | Blank edge on one side | Same page |")
    print("|---|---|---|---|---|")
    for s, r in out.items():
        c = r["confident_wrong"]
        print(f"| {s} | {c['min_conf']:.4f} | {c['same_document']} | {c['a_blank_edge']} | {c['same_page_neighbour_skipped']} |")


if __name__ == "__main__":
    main()

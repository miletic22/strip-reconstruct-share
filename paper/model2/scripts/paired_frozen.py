"""Paired differences over the 25 frozen-test documents, with 95% bootstrap intervals
over documents (seed 0, 5,000 resamples, percentile [125], [4874]), the same method as
model2_readable_page/gap_filler/d2_paired.py. Reads only the per-document `doc_recall`
of the shipped frozen_*.json in this repository; writes generated/paired.json here.
JSON only, no models are run.

With --out DIR it also writes the per-document paired differences and their summary:
DIR/paired_differences.csv (one row per contrast and document) and
DIR/paired_differences_summary.json (mean, 95% interval, resampling unit, seed, resamples, n).
Deterministic: fixed seed, documents sorted by id.

    python3 scripts/paired_frozen.py [--out generated]
"""
import argparse
import csv
import json
import random
from pathlib import Path

SHARE = Path(__file__).resolve().parents[3] / "model2_readable_page" / "results" / "final"  # repo root = parents[3]
OUT = Path(__file__).resolve().parents[1] / "generated" / "paired.json"
SEED, RESAMPLES = 0, 5000


def load(cfg):
    return json.loads((SHARE / f"frozen_{cfg}.json").read_text())["doc_recall"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None,
                    help="directory for paired_differences.csv and paired_differences_summary.json")
    args = ap.parse_args()
    r = {c: load(c) for c in ("full", "today", "nowords", "nofill", "true")}
    rows = []
    contrasts = {"full_vs_today": ("full", "today"), "word_correction": ("full", "nowords"),
                 "filler": ("full", "nofill"), "true_order": ("true", "full")}
    out = {"source": "share repo model2_readable_page/results/final/frozen_<cfg>.json -> doc_recall",
           "method": "mean of per-document differences; paired bootstrap over documents, seed 0, 5000, percentile",
           "pairs": {}}
    for name, (a, b) in contrasts.items():
        ks = sorted(set(r[a]) & set(r[b]))
        diff = [r[a][k] - r[b][k] for k in ks]
        rows += [{"contrast": name, "document": k, "a": a, "b": b, "recall_a": r[a][k],
                  "recall_b": r[b][k], "diff": d} for k, d in zip(ks, diff)]
        rng = random.Random(SEED)
        bs = sorted(sum(rng.choice(diff) for _ in ks) / len(ks) for _ in range(RESAMPLES))
        out["pairs"][name] = {"docs": len(ks), "a": a, "b": b, "mean_diff": sum(diff) / len(ks),
                              "ci95": [bs[125], bs[4874]], "better": sum(x > 0 for x in diff),
                              "worse": sum(x < 0 for x in diff)}
        p = out["pairs"][name]
        print(f"{name:16s} {p['mean_diff']:+.4f} ({p['ci95'][0]:+.4f} to {p['ci95'][1]:+.4f}) better {p['better']} worse {p['worse']}")
    # per-document means (unweighted), for the text
    out["per_doc_mean"] = {c: sum(v.values()) / len(v) for c, v in r.items()}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "paired_differences.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        summary = {
            "source": out["source"],
            "per_document_file": "paired_differences.csv",
            "measure": "document word recall (doc_recall); difference = recall_a - recall_b",
            "statistic": "mean of per-document differences",
            "interval": "95% percentile bootstrap, sorted resample means at index 125 and 4874",
            "resampling_unit": "document (paired: both configurations resampled together)",
            "seed": SEED, "rng": "Python random.Random(seed), reseeded per contrast",
            "resamples": RESAMPLES,
            "contrasts": {k: {"n": v["docs"], "a": v["a"], "b": v["b"], "mean_diff": v["mean_diff"],
                              "ci95": v["ci95"], "better": v["better"], "worse": v["worse"],
                              "ties": v["docs"] - v["better"] - v["worse"]}
                          for k, v in out["pairs"].items()},
        }
        (args.out / "paired_differences_summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()

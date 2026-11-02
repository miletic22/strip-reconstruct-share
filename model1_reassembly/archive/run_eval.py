"""Solve each test dataset with and without the language model; score both.

Generation 1 (strip.pipeline). Needs models/sr.joblib, which is not shipped; kept for the record.

usage: run_eval.py --model models/sr.joblib data/test_a data/test_b [--out runs/results]
Writes <out>/<dataset>.<variant>.solution.json, <out>/results.json and <out>/results.md.
"""
import argparse
import json
import time
from pathlib import Path

from strip.contract import GroundTruth, load_manifest
from strip.evaluate import evaluate
from strip.lm import LineScorer
from strip.pipeline import prepare, solve
from strip.weights import joblib_load

KEYS = [("neighbor_accuracy", "neighbour acc."), ("join_precision", "join precision"),
        ("perfect_page_rate", "perfect pages"), ("page_ari", "page grouping (ARI)"),
        ("flip_accuracy", "orientation acc."), ("literature_accuracy", "literature metric")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", type=Path, nargs="+")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/results"))
    ap.add_argument("--threshold", type=float, default=0.1)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bundle = joblib_load(args.model)
    scorer = LineScorer()

    results = {}
    for ds in args.datasets:
        prep = prepare(ds, 12, with_labels=False, scorer=scorer)
        gt = GroundTruth.load(ds / "ground_truth.json")
        ids = {p["id"] for p in load_manifest(ds)["pieces"]}
        for variant, sc in [("no_lm", None), ("lm", scorer)]:
            t = time.time()
            sol = solve(prep, bundle, sc, args.threshold)
            secs = time.time() - t
            sol.save(args.out / f"{ds.name}.{variant}.solution.json")
            r = evaluate(gt, sol, ids)
            r["solve_seconds"] = secs
            results[f"{ds.name}/{variant}"] = r
            print(f"{ds.name:<24}{variant:<7} nbr={r['neighbor_accuracy']:.3f} prec={r['join_precision']:.3f} "
                  f"perfect={r['perfect_page_rate']:.3f} flip={r['flip_accuracy']:.3f} ({secs:.0f}s)", flush=True)

    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    cuts = sorted({c for r in results.values() for c in r["neighbor_accuracy_by_cut"]})
    lines = ["| dataset | LM | " + " | ".join(n for _, n in KEYS) + " | " +
             " | ".join(f"nbr: {c}" for c in cuts) + " |",
             "|" + "---|" * (2 + len(KEYS) + len(cuts))]
    for key, r in results.items():
        ds, variant = key.split("/")
        by = r["neighbor_accuracy_by_cut"]
        lines.append(f"| {ds} | {'yes' if variant == 'lm' else 'no'} | " +
                     " | ".join(f"{r[k]:.3f}" for k, _ in KEYS) + " | " +
                     " | ".join(f"{by[c]['accuracy']:.3f} (n={by[c]['n']})" if c in by else "–" for c in cuts) + " |")
    (args.out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

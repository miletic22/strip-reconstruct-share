"""Train one scorer per feature set and score each on held-out datasets.

usage: ablation.py --train data/train_* --test data/practice_stack [--sets all pixels layout]
Writes runs/ablation/<set>/<dataset>.json and prints a table.
"""
import argparse
import json
from pathlib import Path

import joblib

from strip.contract import GroundTruth, load_manifest
from strip.evaluate import evaluate
from strip.solver import solve
from strip.train import FEATURE_SETS, train

KEYS = ["neighbor_accuracy", "join_precision", "perfect_page_rate", "page_ari", "flip_accuracy"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--test", type=Path, nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["pixels", "layout", "all"])
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=Path("runs/ablation"))
    args = ap.parse_args()

    results = {}
    for name in args.sets:
        model_path = Path(f"models/joins_{name}.joblib")
        print(f"training {name}")
        model = train(args.train, FEATURE_SETS[name], workers=12)
        joblib.dump({"model": model, "columns": FEATURE_SETS[name],
                     "trained_on": [str(d) for d in args.train]}, model_path)
        for ds in args.test:
            sol = solve(ds, model_path, args.threshold, workers=12, verbose=False)
            out = args.out / name / f"{ds.name}.json"
            sol.save(out.with_suffix(".solution.json"))
            gt = GroundTruth.load(ds / "ground_truth.json")
            r = evaluate(gt, sol, {p["id"] for p in load_manifest(ds)["pieces"]})
            out.write_text(json.dumps(r, indent=1))
            results[(name, ds.name)] = r

    cuts = sorted({k for r in results.values() for k in r["neighbor_accuracy_by_cut"]})
    head = f"{'features':<10}{'dataset':<22}" + "".join(f"{k[:12]:>13}" for k in KEYS) + \
        "".join(f"{'nbr:' + c[:8]:>14}" for c in cuts)
    print(head)
    for (name, ds), r in results.items():
        row = f"{name:<10}{ds:<22}" + "".join(f"{r[k]:>13.3f}" for k in KEYS)
        row += "".join(f"{r['neighbor_accuracy_by_cut'].get(c, {}).get('accuracy', float('nan')):>14.3f}" for c in cuts)
        print(row)


if __name__ == "__main__":
    main()

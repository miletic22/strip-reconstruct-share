"""Train the join scorer on synthetic datasets with ground truth.

Train and test sets must come from different source documents: the scorer is
judged on pages it has never seen.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .contract import GroundTruth, load_manifest
from .features import NAMES, join_labels, make_views, pair_features, same_piece
from .pieces import load_dataset

FEATURE_SETS = {
    "all": NAMES,
    "pixels": ["ncc", "shift", "ink_i", "ink_j", "rough_i", "rough_j", "ncc_words", "words_i", "words_j"],
    "layout": ["width_diff", "tint_diff", "pitch_resid", "pitch_k", "xh_diff", "margin_diff",
               "ink_i", "ink_j", "rough_i", "rough_j"],
}


def dataset_rows(dataset: Path, workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    pieces = load_dataset(dataset, load_manifest(dataset), workers)
    views = make_views(pieces)
    F = pair_features(views)
    y = join_labels(views, GroundTruth.load(Path(dataset) / "ground_truth.json"))
    keep = ~same_piece(len(views))
    return F[keep], y[keep]


def train(datasets: list[Path], columns: list[str], workers: int = 8):
    X, Y = [], []
    for ds in datasets:
        t = time.time()
        x, y = dataset_rows(ds, workers)
        X.append(x)
        Y.append(y)
        print(f"  {ds}: {len(y):,} pairs, {int(y.sum())} joins ({time.time() - t:.1f}s)")
    X, Y = np.concatenate(X), np.concatenate(Y)
    cols = [NAMES.index(c) for c in columns]
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=0)
    model.fit(X[:, cols], Y)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", type=Path, nargs="+")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="all")
    ap.add_argument("--out", type=Path, default=Path("models/joins.joblib"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    columns = FEATURE_SETS[args.features]
    model = train(args.datasets, columns, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "columns": columns,
                 "trained_on": [str(d) for d in args.datasets]}, args.out)
    print(f"saved {args.out} ({args.features}: {', '.join(columns)})")


if __name__ == "__main__":
    main()

"""Sweep the join threshold, with and without Sinkhorn normalisation of P."""
import sys
from pathlib import Path
import joblib, numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.evaluate import evaluate
from strip.features import make_views, pair_features
from strip.pieces import load_dataset
from strip.solver import assemble, join_probabilities, sinkhorn

if __name__ == "__main__":
    ds, model = Path(sys.argv[1]), sys.argv[2]
    gt = GroundTruth.load(ds / "ground_truth.json")
    views = make_views(load_dataset(ds, load_manifest(ds), 12))
    b = joblib.load(model)
    P = join_probabilities(b["model"], pair_features(views), b["columns"])
    for norm in ["raw", "sinkhorn"]:
        Q = P if norm == "raw" else sinkhorn(P)
        for t in [0.5, 0.3, 0.1, 0.03, 0.01, 0.001]:
            r = evaluate(gt, assemble(views, Q, t))
            print(f"{norm:<9} t={t:<6} nbr={r['neighbor_accuracy']:.3f} prec={r['join_precision']:.3f} "
                  f"perfect={r['perfect_page_rate']:.3f} ari={r['page_ari']:.3f} lit={r['literature_accuracy']:.3f}")

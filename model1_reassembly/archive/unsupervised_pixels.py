"""Assemble from raw pixel similarity only (no trained model): exp(beta * (ncc + ncc_words))."""
import sys
from pathlib import Path
import numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.evaluate import evaluate
from strip.features import NAMES, make_views, pair_features, same_piece
from strip.pieces import load_dataset
from strip.solver import assemble, sinkhorn

if __name__ == "__main__":
    ds = Path(sys.argv[1])
    gt = GroundTruth.load(ds / "ground_truth.json")
    views = make_views(load_dataset(ds, load_manifest(ds), 12))
    F = pair_features(views)
    sim = F[..., NAMES.index("ncc")] + F[..., NAMES.index("ncc_words")]
    for beta in [5, 10, 20]:
        P = np.exp(beta * (sim - sim.max()))
        P[same_piece(len(views))] = 0
        for t in [0.3, 0.1, 0.03]:
            r = evaluate(gt, assemble(views, sinkhorn(P), t, allow_flips=False))
            print(f"beta={beta:<3} t={t:<5} nbr={r['neighbor_accuracy']:.3f} prec={r['join_precision']:.3f} lit={r['literature_accuracy']:.3f} perfect={r['perfect_page_rate']:.3f}")
    # Greedy on raw similarity, no threshold: does the evidence itself suffice?
    S = sim.copy(); S[same_piece(len(views))] = -9
    r = evaluate(gt, assemble(views, S, -5, allow_flips=False))
    print(f"greedy raw sim, no threshold: nbr={r['neighbor_accuracy']:.3f} prec={r['join_precision']:.3f} lit={r['literature_accuracy']:.3f} flip={r['flip_accuracy']:.3f}")
    # mutual-best check: is the true partner i's single best?
    S[:, 1::2] = -9
    y_best = np.argmax(S, axis=1)
    idx = {(v.id, v.flipped): k for k, v in enumerate(views)}
    hits = tot = 0
    for page in gt.pages.values():
        ids = [p for p in page.strip_ids if p]
        for a, b in zip(ids, ids[1:]):
            tot += 1; hits += y_best[idx[(a, False)]] == idx[(b, False)]
    print(f"true lower partner is the argmax for {hits / tot:.3f} of upright upper strips")

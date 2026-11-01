"""Re-run assembly variants on one dataset without retraining (orientation gate sweep)."""
import sys
from pathlib import Path
import joblib
from strip.contract import GroundTruth
from strip.evaluate import evaluate
from strip.lm import LineScorer
from strip.pipeline import prepare, solve
import strip.solver as so

if __name__ == "__main__":
    ds, model = Path(sys.argv[1]), joblib.load(sys.argv[2])
    gt = GroundTruth.load(ds / "ground_truth.json")
    sc = LineScorer()
    prep = prepare(ds, 12, False, sc)
    for gate in [1e9, 3.0, 2.0, 1.0]:
        so.ORIENT_GATE = gate
        for name, s in [("no_lm", None), ("lm", sc)]:
            r = evaluate(gt, solve(prep, model, s, 0.1))
            print(f"gate={gate:<6} {name:<6} nbr={r['neighbor_accuracy']:.3f} prec={r['join_precision']:.3f} flip={r['flip_accuracy']:.3f} strict={r['strict_neighbor_acc']:.3f}", flush=True)

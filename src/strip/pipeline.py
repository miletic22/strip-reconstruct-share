"""Two-stage pipeline: train and solve.

  train:  stage 1 (pixels + layout, every pair) is cross-fitted, so the stage-1
          scores stage 2 learns from are out-of-sample, as they will be at test
          time. Stage 2 is trained twice, with and without the language model,
          so every run can report what the LM adds.
  solve:  extract -> OCR -> orientation classifier -> stage-1 features ->
          candidates -> LM -> stage 2 -> Sinkhorn -> greedy assembly ->
          page orientation.

Generation 1; its model is not shipped and no console script is registered.

usage:
  python -m strip.pipeline train data/train_a data/train_b data/train_c --out models/two_stage.joblib
  python -m strip.pipeline solve data/test runs/test.json [--no-lm] [--threshold 0.1]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .contract import GroundTruth, Solution, load_manifest
from .features import PairFeaturizer, join_labels, make_views, same_piece
from .lm import LineScorer
from .ocr import read_pieces
from .pieces import load_dataset
from .rerank import NAMES2, candidates, scatter, stage2_features
from .orientation import NAMES as ORIENT_NAMES
from .orientation import apply as apply_orientation
from .orientation import fit as fit_orientation
from .orientation import orientation_features
from .solver import allows_flips, assemble, sinkhorn
from .weights import joblib_load

TOP_K = 8
ORIENT_NO_LM = [ORIENT_NAMES.index(c) for c in ("read_diff", "glyph")]
NEG_PER_SET = 1_500_000   # stage-1 negatives sampled per dataset; all positives are kept
NO_LM = [c for c in NAMES2 if not c.startswith("lm_")]


def _gbm() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


@dataclass
class Prepared:
    name: str
    views: list
    F: np.ndarray | None          # dense features; only kept for (small) training sets
    feat: PairFeaturizer
    texts: list
    y: np.ndarray | None
    allow_flips: bool = True
    orient_X: np.ndarray | None = None     # per-piece orientation cues (orientation.NAMES)
    flipped: np.ndarray | None = None      # truth, training sets only


def prepare(dataset: Path, workers: int, with_labels: bool,
            scorer: LineScorer | None = None) -> Prepared:
    t = time.time()
    manifest = load_manifest(dataset)
    pieces = load_dataset(dataset, manifest, workers)
    views = make_views(pieces)
    feat = PairFeaturizer(views)
    F = feat.block(np.arange(len(views))) if with_labels else None
    texts = read_pieces(pieces, workers)
    orient_X = orientation_features(pieces, texts, scorer)
    y = flipped = None
    if with_labels:
        gt = GroundTruth.load(dataset / "ground_truth.json")
        y = join_labels(views, gt)
        flipped = np.array([gt.pieces[p.id].flipped for p in pieces])
    print(f"  prepared {dataset.name}: {len(pieces)} pieces ({time.time() - t:.1f}s)", flush=True)
    return Prepared(dataset.name, views, F, feat, texts, y, allows_flips(manifest), orient_X, flipped)


def orient(prep: Prepared, bundle: dict, use_lm: bool) -> None:
    """Replace per-view orientation scores with the trained classifier's log-odds."""
    if use_lm:
        apply_orientation(bundle["orient"], prep.orient_X, prep.views)
    else:
        apply_orientation(bundle["orient_no_lm"], prep.orient_X[:, ORIENT_NO_LM], prep.views)


def stage1_probs(model, prep: "Prepared", block: int = 256) -> np.ndarray:
    n = len(prep.views)
    P = np.empty((n, n), np.float32)
    for s in range(0, n, block):
        rows = np.arange(s, min(s + block, n))
        F = prep.F[rows] if prep.F is not None else prep.feat.block(rows)
        P[rows] = model.predict_proba(F.reshape(len(rows) * n, -1))[:, 1].reshape(len(rows), n)
    P[same_piece(n)] = 0.0
    return P


def _fit_stage1(sets: list[Prepared]):
    """Fit on every true join and a fixed-size sample of non-joins per dataset.

    Sampling shifts the probabilities but not their order, and stage 2 is
    trained on stage-1 outputs produced the same way, so it learns the shift.
    """
    rng = np.random.default_rng(0)
    X, Y = [], []
    for s in sets:
        keep = ~same_piece(len(s.views))
        F, y = s.F[keep], s.y[keep]
        neg = np.flatnonzero(y == 0)
        neg = rng.choice(neg, size=min(NEG_PER_SET, neg.size), replace=False)
        idx = np.concatenate([np.flatnonzero(y == 1), neg])
        X.append(F[idx])
        Y.append(y[idx])
    return _gbm().fit(np.concatenate(X), np.concatenate(Y))


def train(datasets: list[Path], out: Path, workers: int) -> None:
    scorer = LineScorer()
    sets = [prepare(d, workers, True, scorer) for d in datasets]
    OX = np.concatenate([s.orient_X for s in sets])
    OY = np.concatenate([s.flipped for s in sets])
    orient_models = {"orient": fit_orientation(OX, OY),
                     "orient_no_lm": fit_orientation(OX[:, ORIENT_NO_LM], OY)}
    for s in sets:
        orient(s, orient_models, use_lm=True)
    t = time.time()
    oof = [stage1_probs(_fit_stage1([o for o in sets if o is not s]), s) for s in sets]
    final1 = _fit_stage1(sets)
    print(f"  stage 1 cross-fitted ({time.time() - t:.1f}s)", flush=True)
    X2, Y2 = [], []
    for s, P1 in zip(sets, oof):
        cand = candidates(P1, TOP_K)
        y = s.y[cand[:, 0], cand[:, 1]]
        recall = y.sum() / max(s.y.sum(), 1)
        t = time.time()
        X2.append(stage2_features(P1, sinkhorn(P1), cand, s.views, s.texts, scorer))
        Y2.append(y)
        print(f"  {s.name}: {len(cand):,} candidates, recall of true joins {recall:.3f}, "
              f"LM on {int(X2[-1][:, NAMES2.index('lm_has')].sum()):,} ({time.time() - t:.1f}s)", flush=True)
    X2, Y2 = np.concatenate(X2), np.concatenate(Y2)
    no_lm = [NAMES2.index(c) for c in NO_LM]
    bundle = {
        "stage1": final1,
        "stage2": _gbm().fit(X2, Y2),
        "stage2_no_lm": _gbm().fit(X2[:, no_lm], Y2),
        **orient_models,
        "top_k": TOP_K,
        "trained_on": [str(d) for d in datasets],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    print(f"saved {out}")


def solve(prep: Prepared, bundle: dict, scorer: LineScorer | None, threshold: float,
          trace: dict | None = None) -> Solution:
    orient(prep, bundle, use_lm=scorer is not None)
    P1 = stage1_probs(bundle["stage1"], prep)
    cand = candidates(P1, bundle["top_k"])
    X2 = stage2_features(P1, sinkhorn(P1), cand, prep.views, prep.texts, scorer)
    if scorer is None:
        p2 = bundle["stage2_no_lm"].predict_proba(X2[:, [NAMES2.index(c) for c in NO_LM]])[:, 1]
    else:
        p2 = bundle["stage2"].predict_proba(X2)[:, 1]
    P2 = scatter(len(prep.views), cand, p2)
    S = sinkhorn(P2)
    sol = assemble(prep.views, S, threshold, prep.allow_flips)
    if trace is not None:
        trace.update(P1=P1, cand=cand, X2=X2, p2=p2, S=S)
    return sol


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("datasets", type=Path, nargs="+")
    t.add_argument("--out", type=Path, default=Path("models/two_stage.joblib"))
    s = sub.add_parser("solve")
    s.add_argument("dataset", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--model", type=Path, default=Path("models/two_stage.joblib"))
    s.add_argument("--no-lm", action="store_true")
    s.add_argument("--threshold", type=float, default=0.1)
    for p in (t, s):
        p.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if args.cmd == "train":
        train(args.datasets, args.out, args.workers)
    else:
        bundle = joblib_load(args.model)
        scorer = None if args.no_lm else LineScorer()
        prep = prepare(args.dataset, args.workers, with_labels=False, scorer=scorer)
        sol = solve(prep, bundle, scorer, args.threshold)
        sol.save(args.out)
        print(f"wrote {args.out}: {len(sol.chains)} chains")


if __name__ == "__main__":
    main()

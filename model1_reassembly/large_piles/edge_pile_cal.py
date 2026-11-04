"""Pile-scale correction of the EdgeNet log-odds (docs/calibration_review.md, item 2).

    uv run python model1_reassembly/large_piles/edge_pile_cal.py fit <edge_cal.json> <out_cal.json> <pile> <sparse.npz> [...]
    uv run python model1_reassembly/large_piles/edge_pile_cal.py report <cal.json> <pile> <sparse.npz> [...]

strip.deep.calibrate fits the EdgeNet calibration on sets of about 600 strips; strip.scale swaps
its base rate for 1/(m - 1) at pile size. The relative features (margins, row z) change with m,
so swapping the prior does not make the shortlist log-odds L calibrated in a pile. Here a
logistic y ~ a * L + b + c * log(m - 1) is fitted on the shortlisted (view, candidate) pairs of
dev piles (strip.scale output, m views; y: the candidate is the view's true successor,
orientation included). It is fitted on the pages of the calibration's fit documents only
(`fit_docs`, the disjoint document split of strip.deep.calibrate), and reliability is reported
on the pages of its `heldout_docs`. The output is the edge calibration with a "pile" block,
which strip.scale applies (scale.pile_map); the block is increasing in L, so it changes no
shortlist order, only the log-odds that the contour step adds to."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pile_rerank import labels  # noqa: E402

from strip.scale import pile_map  # noqa: E402


def pairs(pile: Path, sparse: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Shortlisted pairs: log-odds, truth, each pair's page document; and m."""
    z = dict(np.load(sparse))
    Y, pages = labels(pile, z)
    L = z["val"]
    ok = np.isfinite(L) & (z["idx"] >= 0)
    doc = np.repeat(np.array([p.split("/")[0].rsplit("_p", 1)[0] for p in pages])[:, None], L.shape[1], 1)
    return L[ok].astype(np.float64), Y[ok], doc[ok], len(L)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    e = np.linspace(0, 1, bins + 1)
    ece, rows = 0.0, []
    for k, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        s = (p >= lo) & ((p < hi) if k < bins - 1 else (p <= hi))
        if s.any():
            ece += s.mean() * abs(p[s].mean() - y[s].mean())
            rows.append([round(lo, 1), int(s.sum()), round(float(p[s].mean()), 4), round(float(y[s].mean()), 4)])
    return {"pairs": int(len(y)), "ece": round(float(ece), 4), "brier": round(float(np.mean((p - y) ** 2)), 5), "bins": rows}


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "fit":
        base, out, rest = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
    else:
        base, out, rest = Path(sys.argv[2]), None, sys.argv[3:]
    cal = json.loads(base.read_text())
    items = [(Path(a), Path(b)) for a, b in zip(rest[::2], rest[1::2])]
    data = [pairs(pl, sp) for pl, sp in items]
    fit_docs, held_docs = set(cal["fit_docs"]), set(cal["heldout_docs"])
    if cmd == "fit":
        assert "pile" not in cal, f"{base} already has a pile block"
        X, Y = [], []
        for L, y, d, m in data:
            s = np.isin(d, list(fit_docs))
            X.append(np.stack([L[s], np.full(s.sum(), np.log(max(m - 1, 2)))], 1))
            Y.append(y[s])
        X, Y = np.concatenate(X), np.concatenate(Y).astype(np.float64)

        def nll(w):
            z = w[0] * X[:, 0] + w[1] + w[2] * X[:, 1]
            return np.sum(Y * np.logaddexp(0, -z) + (1 - Y) * np.logaddexp(0, z)) / len(Y)
        a, b, c = minimize(nll, [1.0, 0.0, 0.0], method="BFGS").x
        cal["pile"] = {"a": float(a), "b": float(b), "c": float(c), "form": "a * L + b + c * log(m - 1)",
                       "fit_on": [f"{pl}: {sp}" for pl, sp in items], "fit_pairs": int(len(Y)),
                       "fit_true": int(Y.sum())}
    rep = {}
    for (pl, sp), (L, y, d, m) in zip(items, data):
        s = np.isin(d, list(held_docs))
        q = 1 / (1 + np.exp(-L[s]))
        r = {"m": m, "raw": reliability(q, y[s])}
        if "pile" in cal:
            r["pile"] = reliability(1 / (1 + np.exp(-pile_map(L[s], cal["pile"], m).astype(np.float64))), y[s])
        rep[f"{pl.name}: {sp.name}"] = r
    if out is not None:
        cal["pile"]["heldout_reliability"] = {k: {kk: (vv if kk == "m" else {x: v for x, v in vv.items() if x != "bins"})
                                                  for kk, vv in r.items()} for k, r in rep.items()}
        assert not out.exists(), f"{out} exists"
        out.write_text(json.dumps(cal, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

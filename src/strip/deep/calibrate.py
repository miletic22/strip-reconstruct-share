"""Calibrate EdgeNet / PairNet scores to log-odds on held-out synthetic pages.

    python -m strip.deep.calibrate --cache runs/deep/cache/sr_v1 --edgenet models/deep/edgenet.pt
        [--pairnet models/deep/pairnet.pt] --out models/deep/calibration.json

The held-out pages are those of the validation documents (train.PageStore,
split by source document; never D1-D3). They are pooled into mixed sets of
`--pages` pages, every ordered pair of strips is scored, and a logistic
regression (Platt scaling: temperature and bias) maps the raw score to the
log-odds of being the true successor. The fitted bias holds the set's base rate
`pi`; compat.py replaces it with the base rate of the dataset at hand. For
PairNet, a second logistic regression on (EdgeNet score, PairNet logit) is
fitted among EdgeNet's top-k candidates, as compat.py uses it.

The validation documents are split once into two disjoint halves: the first half
of the sets is drawn from the fit documents, the second half from the held-out
documents, so reliability (ECE, Brier, log loss) is reported on pages and documents
the fit never saw. Within a half, the sets do not share pages unless the half has
fewer than `--sets / 2 * --pages` pages. (Calibration files written before
November 2026 drew every set from all validation pages, so their held-out pages
overlapped the fit pages; their `heldout` numbers are optimistic.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .compat import calib_features, candidates, edge_scores, pair_logits
from .model import STRIDE, aligned_scores
from .train import PageStore, device, embed_full, load_edgenet, load_pairnet


def gather(store: PageStore, idx) -> tuple:
    tops, bots, widths, page, kk = [], [], [], [], []
    for j, i in enumerate(idx):
        pg = store.pages[i]
        for s in range(len(pg["k"])):
            tops.append(pg["top"][s]); bots.append(pg["bot"][s]); widths.append(pg["width"][s])
            page.append(j); kk.append(pg["k"][s])
    w = max(t.shape[1] for t in tops)
    T = np.stack([np.pad(t, ((0, 0), (0, w - t.shape[1]))) for t in tops])
    B = np.stack([np.pad(b, ((0, 0), (0, w - b.shape[1]))) for b in bots])
    page, kk = np.array(page), np.array(kk)
    Y = (page[:, None] == page[None, :]) & (kk[None, :] == kk[:, None] + 1)
    return T, B, np.array(widths), Y


def disjoint_sets(docs: list[str], n_sets: int, pages: int, rng) -> tuple[list, list]:
    """Page indices of `n_sets // 2` fit sets and `n_sets - n_sets // 2` held-out sets, the
    two from disjoint halves of the documents. Within a half, pages repeat across sets
    only when the half runs out of pages."""
    names = sorted(set(docs))
    held = set(rng.permutation(names)[: len(names) // 2].tolist())

    def draw(mask, n):
        pool = np.flatnonzero(mask)
        order, out = rng.permutation(pool), []
        for _ in range(n):
            if len(order) < pages:
                print(f"calibrate: only {len(pool)} pages in this half; pages repeat across sets", flush=True)
                order = np.concatenate([order, rng.permutation(pool)])
            out.append(order[:pages])
            order = order[pages:]
        return out

    is_held = np.array([d in held for d in docs])
    return draw(~is_held, n_sets // 2), draw(is_held, n_sets - n_sets // 2)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    ece, rows = 0.0, []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (p >= a) & (p < b) if b < 1 else (p >= a)
        if s.sum():
            ece += s.sum() / len(p) * abs(p[s].mean() - y[s].mean())
            rows.append([round(float(a), 1), int(s.sum()), round(float(p[s].mean()), 4), round(float(y[s].mean()), 4)])
    eps = 1e-7
    return {"ece": float(ece), "brier": float(np.mean((p - y) ** 2)),
            "logloss": float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))), "bins": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, nargs="+", required=True)
    ap.add_argument("--edgenet", type=Path, required=True)
    ap.add_argument("--pairnet", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pages", type=int, default=20)
    ap.add_argument("--sets", type=int, default=6)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--max-shift", type=int, default=160)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--dev", nargs=2, metavar=("DATASET", "COMPAT_NPZ"),
                    help="also fit on a real development set (D3 only, per docs/evaluation_protocol.md): "
                         "its ground truth and a compat.py output made with the same EdgeNet")
    a = ap.parse_args()
    dev = device()
    va = PageStore(a.cache, a.val_frac, "val")
    edgenet = load_edgenet(a.edgenet, dev)
    pairnet = load_pairnet(a.pairnet, dev) if a.pairnet else None
    rng = np.random.default_rng(0)
    fit_idx, test_idx = disjoint_sets([pg["doc"] for pg in va.pages], a.sets, a.pages, rng)
    sets = []
    for idx in fit_idx + test_idx:
        T, B, W, Y = gather(va, idx)
        S, sh, _, _ = edge_scores(edgenet, T, B, W, a.max_shift, not a.no_tta, dev)
        off = ~np.eye(len(S), dtype=bool)
        rec = {"S": calib_features(S)[off], "Y": Y[off], "m": len(S)}
        if pairnet is not None:
            S2 = S.copy()
            np.fill_diagonal(S2, -np.inf)
            pairs = candidates(S2, a.topk)
            z = pair_logits(pairnet, T, B, W, pairs, sh[pairs[:, 0], pairs[:, 1]], dev)
            rec["cand"] = (S[pairs[:, 0], pairs[:, 1]], z, Y[pairs[:, 0], pairs[:, 1]])
        sets.append(rec)
        print(f"set: {len(S)} strips, {int(Y.sum())} true joins", flush=True)
    fit, test = sets[: len(fit_idx)], sets[len(fit_idx):]
    out = {"pages_per_set": a.pages, "sets": a.sets, "val_docs": len(va.docs), "split": "documents",
           "fit_docs": sorted({va.pages[i]["doc"] for s in fit_idx for i in s}),
           "heldout_docs": sorted({va.pages[i]["doc"] for s in test_idx for i in s})}

    x = np.concatenate([s["S"] for s in fit])
    y = np.concatenate([s["Y"] for s in fit])
    wt = np.ones(len(y))
    if a.dev:
        # real development pile: every ordered pair, weighted so that the synthetic
        # sets and the real set count equally
        from ..contract import GroundTruth
        from ..evaluate import true_pairs
        gt = GroundTruth.load(Path(a.dev[0]) / "ground_truth.json")
        z = np.load(a.dev[1])
        ids = [str(v) for v in z["ids"]]
        pos = {p: k for k, p in enumerate(ids)}
        Sd = z["S_edge"].astype(np.float64)
        Yd = np.zeros_like(Sd, dtype=bool)
        for (u, v) in true_pairs(gt):
            Yd[pos[u], pos[v]] = True
        off = ~np.eye(len(Sd), dtype=bool)
        xd, yd = calib_features(Sd)[off], Yd[off]
        out["dev"] = {"dataset": a.dev[0], "pairs": int(len(yd)), "true": int(yd.sum())}
        wt = np.concatenate([wt, np.full(len(yd), len(y) / len(yd))])
        x, y = np.concatenate([x, xd]), np.concatenate([y, yd])
    mu, sd = x.mean(0), x.std(0) + 1e-6
    lr = LogisticRegression(C=100.0, max_iter=2000).fit((x - mu) / sd, y, sample_weight=wt)
    pi = float(np.average(y, weights=wt))
    out["edge"] = {"w": [float(v) for v in lr.coef_[0]], "b": float(lr.intercept_[0]), "pi": pi,
                   "mu": [float(v) for v in mu], "sd": [float(v) for v in sd],
                   "features": ["score", "margin_row", "margin_col", "row_z"],
                   "m_mean": float(np.mean([s["m"] for s in fit]))}
    xt = (np.concatenate([s["S"] for s in test]) - mu) / sd
    yt = np.concatenate([s["Y"] for s in test])
    out["edge"]["heldout"] = reliability(lr.predict_proba(xt)[:, 1], yt)
    print("edge", json.dumps({k: v for k, v in out["edge"].items() if k != "heldout"}),
          {k: v for k, v in out["edge"]["heldout"].items() if k != "bins"}, flush=True)
    if pairnet is not None:
        xc = np.concatenate([np.stack(s["cand"][:2], 1) for s in fit])
        yc = np.concatenate([s["cand"][2] for s in fit])
        lc = LogisticRegression(C=100.0, max_iter=1000).fit(xc, yc)
        out["pair"] = {"w": [float(v) for v in lc.coef_[0]], "b": float(lc.intercept_[0]),
                       "pi": float(yc.mean()), "topk": a.topk}
        xct = np.concatenate([np.stack(s["cand"][:2], 1) for s in test])
        yct = np.concatenate([s["cand"][2] for s in test])
        out["pair"]["heldout"] = reliability(lc.predict_proba(xct)[:, 1], yct)
        # PairNet alone among candidates, for the ablation
        lp = LogisticRegression(C=100.0, max_iter=1000).fit(xc[:, 1:], yc)
        out["pair_only"] = {"w": float(lp.coef_[0, 0]), "b": float(lp.intercept_[0])}
        print("pair", json.dumps({k: v for k, v in out["pair"].items() if k != "heldout"}),
              {k: v for k, v in out["pair"]["heldout"].items() if k != "bins"}, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Cut-contour evidence at pile scale, added to a shortlist compat file (strip.scale).

    uv run python model1_reassembly/large_piles/pile_contour.py <pile_dataset> <edge_sparse.npz> <out.npz> [--k 16]
        [--cache-dir DIR]   (strip features; default <out folder>/cache)

strip.physical's contour channel compares every pair at full resolution, which does not
fit 27,000 views. Here the high-passed contours (sigma 64 px, the setting chosen on train2)
are averaged over POOL px and renormalised, and the correlation over shifts |s| <= 32 px is
computed for all ordered pairs of views in row blocks on the GPU, keeping per row the top-k
candidates and the row statistics, and per column the best two scores. Features per pair are
those of strip.physical.pair_features (score, margin over the row's best other, over the
column's best other, z in the row); a logistic fitted on train2
(runs/deep/sr_train_sideways_v2, the same pooled computation, no flips) turns them into a
log-likelihood ratio. Output: the union of the edge shortlist and the contour top-k per view,
val = edge log-odds (for pairs outside the edge shortlist: the row's lowest shortlisted edge
log-odds, an upper bound) + contour llr; same format as strip.scale (idx, val descending)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from strip.contract import GroundTruth
from strip.dscache import cache_file
from strip.physical import apply_logistic, extract_features, fit_logistic, highpass, positives, views
from strip.weights import record

SIGMA, WINDOW, POOL = 64, 32, 4
TRAIN2 = Path("runs/deep/sr_train_sideways_v2")


def pooled(c: np.ndarray) -> np.ndarray:
    h = highpass(c, SIGMA)
    n, W = h.shape
    W4 = W // POOL
    p = h[:, :W4 * POOL].reshape(n, W4, POOL).mean(2)
    nrm = np.linalg.norm(p, axis=1, keepdims=True)
    return np.where(nrm > 1e-6, p / np.maximum(nrm, 1e-6), 0).astype(np.float32)


def scan(B: np.ndarray, T: np.ndarray, k: int, flips: bool, block: int = 512):
    """Best correlation over shifts for every (row view of B, column view of T)."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    Bt, Tt = torch.from_numpy(B).to(dev), torch.from_numpy(T).to(dev)
    m, W = B.shape
    k = min(k, m - (2 if flips else 1))         # a small pile has fewer candidates than k
    w = WINDOW // POOL
    top_v = np.zeros((m, k), np.float32)
    top_i = np.zeros((m, k), np.int64)
    row_mu, row_sd = np.zeros(m, np.float32), np.zeros(m, np.float32)
    col1 = torch.full((m,), -2.0, device=dev)
    col2 = torch.full((m,), -2.0, device=dev)
    for r0 in range(0, m, block):
        r1 = min(m, r0 + block)
        best = torch.full((r1 - r0, m), -1.0, device=dev)
        for s in range(-w, w + 1):
            lo, hi = max(0, s), min(W, W + s)
            best = torch.maximum(best, Bt[r0:r1, lo - s:hi - s] @ Tt[:, lo:hi].T)
        rows = torch.arange(r0, r1, device=dev)
        best[rows - r0, rows] = -2.0                                        # a strip cannot follow itself
        if flips:
            best[rows - r0, rows ^ 1] = -2.0                                # nor its own other view
        v, i = best.topk(k, dim=1)
        top_v[r0:r1], top_i[r0:r1] = v.cpu().numpy(), i.cpu().numpy()
        ok = best > -1.5
        mu = (best * ok).sum(1) / ok.sum(1)
        sd = torch.sqrt((((best - mu[:, None]) ** 2) * ok).sum(1) / ok.sum(1))
        row_mu[r0:r1], row_sd[r0:r1] = mu.cpu().numpy(), sd.cpu().numpy()
        c = best.topk(2, dim=0).values
        allc = torch.cat([col1[None], col2[None], c], 0).topk(2, dim=0).values
        col1, col2 = allc[0], allc[1]
        print(f"  rows {r1}/{m}", flush=True)
    return top_v, top_i, row_mu, row_sd, col1.cpu().numpy(), col2.cpu().numpy()


def pair_feats(s, i, j, top_v, top_i, row_mu, row_sd, col1, col2):
    """strip.physical.pair_features for given pairs, from the scan's row/column statistics."""
    row_best_other = np.where(top_i[i, 0] == j, top_v[i, 1], top_v[i, 0])
    col_best_other = np.where(np.isclose(col1[j], s), col2[j], col1[j])
    return np.stack([s, s - row_best_other, s - col_best_other, (s - row_mu[i]) / (row_sd[i] + 1e-6)], 1)


def corr_pairs(B, T, i, j):
    w = WINDOW // POOL
    W = B.shape[1]
    best = np.full(len(i), -1.0, np.float32)
    for s in range(-w, w + 1):
        lo, hi = max(0, s), min(W, W + s)
        best = np.maximum(best, np.einsum("nk,nk->n", B[i, lo - s:hi - s], T[j, lo:hi]))
    return best


def fit_train2(k: int) -> dict:
    f = extract_features(TRAIN2, Path("runs/physical/cache") / f"{TRAIN2.name}.npz")
    ids = [str(x) for x in f["ids"]]
    I, J = positives(GroundTruth.load(TRAIN2 / "ground_truth.json"), ids, False)
    B, T = pooled(f["bottom"]), pooled(f["top"])
    st = scan(B, T, k, False)
    rng = np.random.default_rng(0)
    ni, nj = rng.integers(len(ids), size=300_000), rng.integers(len(ids), size=300_000)
    keep = ni != nj
    pi_, pj = np.concatenate([I, ni[keep]]), np.concatenate([J, nj[keep]])
    y = np.concatenate([np.ones(len(I)), np.zeros(keep.sum())])
    X = pair_feats(corr_pairs(B, T, pi_, pj), pi_, pj, *st)
    # weights: negatives stand for all m - 1 non-successors of a row (as strip.physical.sample_pairs)
    w = np.where(y == 1, 1.0, (len(ids) - 2) * len(I) / keep.sum() / len(ids))
    cal = fit_logistic(X, y, w)
    top1 = float(np.mean(st[1][I, 0] == J))
    return {**cal, "train2_top1_pooled": top1}


def fit_sets(sets: list[Path], k: int, cache_dir: Path, n_neg: int = 300_000) -> dict:
    """The logistic fitted as it is applied: views with flips (two per strip, each strip's own
    turned view excluded as a candidate), pooled over several sets (one per pile-sized heap,
    e.g. training cases of several shredder profiles merged). Negatives are weighted per set so
    that they stand for all m - 2 non-successors of a view in that set."""
    Xs, ys, ws, top1 = [], [], [], {}
    rng = np.random.default_rng(0)
    for ds in sets:
        f = views(extract_features(ds, cache_file(cache_dir, ds)), True)
        ids = [str(x) for x in f["ids"][::2]]
        m = len(f["ids"])
        I, J = positives(GroundTruth.load(ds / "ground_truth.json"), ids, True)
        B, T = pooled(f["bottom"]), pooled(f["top"])
        st = scan(B, T, k, True)
        ni, nj = rng.integers(m, size=n_neg), rng.integers(m, size=n_neg)
        keep = (ni != nj) & (ni != (nj ^ 1))
        pi_, pj = np.concatenate([I, ni[keep]]), np.concatenate([J, nj[keep]])
        y = np.concatenate([np.ones(len(I)), np.zeros(keep.sum())])
        Xs.append(pair_feats(corr_pairs(B, T, pi_, pj), pi_, pj, *st))
        ys.append(y)
        ws.append(np.where(y == 1, 1.0, (m - 2) * len(I) / keep.sum() / m))
        top1[str(ds)] = round(float(np.mean(st[1][I, 0] == J)), 4)
        print(f"{ds}: {m} views, {len(I)} true joins, pooled top-1 {top1[str(ds)]}", flush=True)
    cal = fit_logistic(np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws))
    return {**cal, "flips": True, "sets": [str(d) for d in sets], "top1_pooled": top1}


def main() -> None:
    if sys.argv[1:2] == ["fit"]:
        ap = argparse.ArgumentParser(description="pile_contour.py fit <out_cal.json> <set> [<set> ...]")
        ap.add_argument("cmd")
        ap.add_argument("out", type=Path)
        ap.add_argument("sets", type=Path, nargs="+")
        ap.add_argument("--k", type=int, default=16)
        ap.add_argument("--cache-dir", type=Path, required=True)
        a = ap.parse_args()
        assert not a.out.exists(), f"{a.out} exists"
        a.out.write_text(json.dumps(fit_sets(a.sets, a.k, a.cache_dir), indent=1))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("edge", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--cache-dir", type=Path, help="feature cache (default: <out folder>/cache)")
    ap.add_argument("--cal", type=Path, default=Path("models/scale/pile_contour_cal.json"),
                    help="contour calibration (default: the train2 fit without flips; written if missing)")
    a = ap.parse_args()
    cal_path = a.cal
    if not cal_path.exists() and cal_path == Path("models/scale/pile_contour_cal.json"):
        cal_path.write_text(json.dumps(fit_train2(a.k), indent=1))
    cal = json.loads(cal_path.read_text())
    print(f"contour calibration ({cal_path}):", json.dumps(cal["w"]), flush=True)

    z = dict(np.load(a.edge))
    models = json.loads(str(z["info"])).get("models", {}) if "info" in z else {}
    f = views(extract_features(a.dataset, cache_file(a.cache_dir or a.out.parent / "cache", a.dataset)), True)
    assert bool(z["flips"]) and len(z["idx"]) == 2 * len(z["ids"]), "shortlist must be over views (flips_possible)"
    assert [str(x) for x in f["ids"][::2]] == [str(x) for x in z["ids"]]
    B, T = pooled(f["bottom"]), pooled(f["top"])
    st = scan(B, T, a.k, True)
    idx_e, val_e = z["idx"], z["val"]
    m = len(idx_e)
    floor = np.array([v[np.isfinite(v) & (ix >= 0)].min() if (np.isfinite(v) & (ix >= 0)).any() else -30.0
                      for ix, v in zip(idx_e, val_e)])
    K = idx_e.shape[1] + a.k
    idx = np.full((m, K), -1, np.int64)
    val = np.full((m, K), -np.inf, np.float32)
    for r in range(m):
        e = {int(c): float(v) for c, v in zip(idx_e[r], val_e[r]) if c >= 0 and np.isfinite(v)}
        cand = list(e) + [int(c) for c in st[1][r] if int(c) not in e]
        cand = np.array(cand, np.int64)
        s = corr_pairs(B, T, np.full(len(cand), r), cand)
        llr = apply_logistic(pair_feats(s, np.full(len(cand), r), cand, *st), cal)
        tot = np.array([e.get(int(c), floor[r]) for c in cand]) + llr
        o = np.argsort(-tot)[:K]
        idx[r, :len(o)], val[r, :len(o)] = cand[o], tot[o]
    np.savez(a.out, ids=z["ids"], views_flipped=z.get("views_flipped", np.zeros(m, bool)), flips=np.array(True),
             idx=idx, val=val, info=np.array(json.dumps({"contour_k": a.k, "pool": POOL, "sigma": SIGMA,
                                                         "models": {**models, "contour_calibration": record(cal_path)}})))
    print(f"edge + contour shortlist for {m} views -> {a.out}", flush=True)


if __name__ == "__main__":
    main()

"""Full-resolution cut-contour re-scoring of a pile's shortlist (sideways piles).

    uv run python model1_reassembly/large_piles/pile_rerank.py fit   <dev_pile> <compat.npz>
    uv run python model1_reassembly/large_piles/pile_rerank.py apply <pile> <compat.npz> <out.npz>
    ... [--model models/scale/pile_rerank_normal.joblib]   (default: the sideways model)
    ... [--cache-dir DIR]   (strip features; default <out folder>/cache, for fit <compat folder>/cache)

pile_contour.py compares every pair of views on contours pooled to 4 px, which is what fits
27,000 views; the single-page channel (strip.physical, 94.7% on test set C) works at 1 px.
Here only the shortlisted pairs (edge 48 + contour 16 per view) are compared again at full
resolution: contours high-passed at sigma 64 px, unit-normalised, best correlation over
shifts |s| <= 32 px, on the GPU in batches. Features per (view, candidate):
  val       the shortlist log-odds (edge + pooled contour)
  s         full-resolution contour correlation
  s_row     s minus the best s among the view's other candidates
  s_col     s minus the best s with which any other view lists this candidate
  v_row     val minus the view's best other val
  rank      the candidate's rank by val in the view's list
  ok        both contours present (s = 0 when not)
  rms_b     roughness of the view's bottom edge, px (high-passed rms)
  rms_t     roughness of the candidate's top edge: a page edge is straight and has none, and
            without these two the model was sure of joins at blank page-margin strips
Models fitted on the first seven features (the frozen sideways model) get those only.
A gradient-boosted classifier fitted on the dev pile (data/sr_devpile_sideways, training-side
pages only) gives the new log-odds; the shortlist is re-sorted. Nothing is fitted on the pile
it is applied to. -> models/scale/pile_rerank.joblib"""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

from strip.contract import GroundTruth
from strip.dscache import cache_file
from strip.physical import contour_rms, extract_features, highpass, views
from strip.weights import joblib_load, record

SIGMA, WINDOW = 64, 32
MODEL = Path("models/scale/pile_rerank.joblib")
NAMES = ["val", "s", "s_row", "s_col", "v_row", "rank", "ok", "rms_b", "rms_t"]


def unit_hp(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = highpass(c, SIGMA)
    n = np.linalg.norm(h, axis=1, keepdims=True)
    ok = n[:, 0] > 1e-6
    return np.where(ok[:, None], h / np.maximum(n, 1e-6), 0).astype(np.float32), ok


@torch.no_grad()
def pair_corr(B: np.ndarray, T: np.ndarray, I: np.ndarray, J: np.ndarray, batch: int = 8192) -> np.ndarray:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    Bt, Tt = torch.from_numpy(B).to(dev), torch.from_numpy(T).to(dev)
    W = B.shape[1]
    out = np.empty(len(I), np.float32)
    for b in range(0, len(I), batch):
        i = torch.from_numpy(I[b:b + batch]).to(dev)
        j = torch.from_numpy(J[b:b + batch]).to(dev)
        x, y = Bt[i], Tt[j]
        best = torch.full((len(i),), -1.0, device=dev)
        for s in range(-WINDOW, WINDOW + 1):
            lo, hi = max(0, s), min(W, W + s)
            best = torch.maximum(best, (x[:, lo - s:hi - s] * y[:, lo:hi]).sum(1))
        out[b:b + batch] = best.cpu().numpy()
    return out


def features(pile: Path, compat: Path, cache_dir: Path):
    z = dict(np.load(compat))
    f = views(extract_features(pile, cache_file(cache_dir, pile)), True)
    assert bool(z["flips"]) and len(z["idx"]) == 2 * len(z["ids"]), "shortlist must be over views (flips_possible)"
    assert [str(x) for x in f["ids"][::2]] == [str(x) for x in z["ids"]]
    B, okb = unit_hp(f["bottom"])
    T, okt = unit_hp(f["top"])
    idx, val = z["idx"], z["val"]
    m, K = idx.shape
    I = np.repeat(np.arange(m), K)
    J = idx.ravel()
    live = (J >= 0) & np.isfinite(val.ravel())
    s = np.zeros(len(I), np.float32)
    ok = live & okb[I] & okt[np.maximum(J, 0)]
    s[ok] = pair_corr(B, T, I[ok], J[ok])
    S = s.reshape(m, K)
    V = np.where(live.reshape(m, K), val, -np.inf)
    L = live.reshape(m, K)

    def other_best(A):
        A = np.where(L, A, -np.inf)
        o = np.argsort(-A, 1)
        b1 = np.take_along_axis(A, o[:, :1], 1)
        b2 = np.take_along_axis(A, o[:, 1:2], 1)
        return np.where(A >= b1, b2, b1)
    s_row = S - other_best(S)
    v_row = V - other_best(V)
    # column: per candidate view, the best and second-best s from any listing view
    col1 = np.full(m, -np.inf)
    col2 = np.full(m, -np.inf)
    for r in range(m):
        for c, v in zip(idx[r][L[r]], S[r][L[r]]):
            if v > col1[c]:
                col1[c], col2[c] = v, col1[c]
            elif v > col2[c]:
                col2[c] = v
    Jc = np.maximum(idx, 0)
    s_col = S - np.where(np.isclose(col1[Jc], S), col2[Jc], col1[Jc])
    rank = np.argsort(np.argsort(-V, 1), 1).astype(np.float32)
    rb = np.nan_to_num(contour_rms(f["bottom"], SIGMA))
    rt = np.nan_to_num(contour_rms(f["top"], SIGMA))
    X = np.stack([V, S, s_row, s_col, v_row, rank, ok.reshape(m, K).astype(np.float32),
                  np.repeat(rb[:, None], K, 1), rt[Jc]], -1)
    X = np.nan_to_num(np.where(np.isfinite(X), X, -30.0), neginf=-30.0)
    return z, X, L


def main():
    global MODEL
    if "--model" in sys.argv:
        k = sys.argv.index("--model")
        MODEL = Path(sys.argv[k + 1])
        del sys.argv[k:k + 2]
    cache_dir = None
    if "--cache-dir" in sys.argv:
        k = sys.argv.index("--cache-dir")
        cache_dir = Path(sys.argv[k + 1])
        del sys.argv[k:k + 2]
    mode, pile, compat = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out_dir = Path(sys.argv[4]).parent if mode == "apply" else compat.parent
    z, X, L = features(pile, compat, cache_dir or out_dir / "cache")
    idx = z["idx"]
    m, K = idx.shape
    if mode == "fit":
        from sklearn.ensemble import HistGradientBoostingClassifier
        gt = GroundTruth.load(pile / "ground_truth.json")
        ids = [str(x) for x in z["ids"]]
        pos = {p: k for k, p in enumerate(ids)}
        up = lambda p: 2 * pos[p] + int(gt.pieces[p].flipped)
        good = set()
        for page in gt.pages.values():
            s = [x for x in page.strip_ids if x is not None]
            for a, b in zip(s, s[1:]):
                good |= {(up(a), up(b)), (up(b) ^ 1, up(a) ^ 1)}
        Y = np.array([[(r, int(c)) in good for c in idx[r]] for r in range(m)])
        # fit on half the pages' views, report top-1 on the other half
        # sha1 parity, not hash(): Python salts str hashes per process, so the split moved every run
        half = {p: hashlib.sha1(p.encode()).digest()[0] % 2 for p in gt.pages}
        page_of = np.array([half[gt.pieces[ids[v // 2]].page_id] for v in range(m)])
        res = {}
        for name, tr in (("half", page_of == 0), ("all", np.ones(m, bool))):
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
            clf.fit(X[tr][L[tr]], Y[tr][L[tr]])
            if name == "half":
                te = (page_of == 1) & Y.any(1)
                p = np.where(L[te], clf.predict_proba(X[te].reshape(-1, X.shape[-1]))[:, 1].reshape(-1, K), -1)
                res["heldout_top1_new"] = float(Y[te][np.arange(te.sum()), p.argmax(1)].mean())
                res["heldout_top1_val"] = float(Y[te][np.arange(te.sum()), np.where(L[te], X[te][..., 0], -1e9).argmax(1)].mean())
                res["heldout_top1_s"] = float(Y[te][np.arange(te.sum()), np.where(L[te], X[te][..., 1], -1e9).argmax(1)].mean())
            else:
                joblib.dump(clf, MODEL)
        print(json.dumps(res, indent=1))
        return
    clf = joblib_load(MODEL)
    X = X[..., :clf.n_features_in_]
    p = np.clip(clf.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1], 1e-9, 1 - 1e-9).reshape(m, K)
    new = np.where(L, np.log(p / (1 - p)), -np.inf)
    o = np.argsort(-new, 1)
    idx = np.where(np.isfinite(np.take_along_axis(new, o, 1)), np.take_along_axis(idx, o, 1), -1)
    info = json.loads(str(z["info"])) if "info" in z else {}
    info["rerank"] = str(MODEL)
    info["models"] = {**info.get("models", {}), "rerank": record(MODEL)}
    np.savez(sys.argv[4], **{**z, "idx": idx, "val": np.take_along_axis(new, o, 1).astype(np.float32),
                              "info": np.array(json.dumps(info))})
    print(f"re-scored shortlist for {m} views -> {sys.argv[4]}")


if __name__ == "__main__":
    main()

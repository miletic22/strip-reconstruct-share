"""Full-resolution cut-contour re-scoring of a pile's shortlist (sideways piles).

    uv run python model1_reassembly/large_piles/pile_rerank.py fit   <dev_pile> <compat.npz>
    uv run python model1_reassembly/large_piles/pile_rerank.py apply <pile> <compat.npz> <out.npz>
    uv run python model1_reassembly/large_piles/pile_rerank.py crossfit <model.joblib> <folds> <pile> <compat.npz> [...] --cache-dir DIR
    uv run python model1_reassembly/large_piles/pile_rerank.py apply-oof <dev_pile> <compat.npz> <out.npz> --model <model.joblib>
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


def labels(pile: Path, z: dict) -> tuple[np.ndarray, list[str]]:
    """Y[view, slot]: the slot's candidate is the view's true successor (orientation included);
    and each view's page id."""
    gt = GroundTruth.load(pile / "ground_truth.json")
    ids = [str(x) for x in z["ids"]]
    pos = {p: k for k, p in enumerate(ids)}
    up = lambda p: 2 * pos[p] + int(gt.pieces[p].flipped)
    good = set()
    for page in gt.pages.values():
        s = [x for x in page.strip_ids if x is not None]
        for a, b in zip(s, s[1:]):
            good |= {(up(a), up(b)), (up(b) ^ 1, up(a) ^ 1)}
    idx = z["idx"]
    Y = np.array([[(r, int(c)) in good for c in idx[r]] for r in range(len(idx))])
    return Y, [gt.pieces[ids[v // 2]].page_id for v in range(len(idx))]


def fold_of(page_id: str, k: int) -> int:
    """Cross-fitting fold of a page: by its page id, so a page shredded in several dev piles
    (under different profiles) is in the same fold in every one of them."""
    return hashlib.sha1(page_id.encode()).digest()[1] % k


def fold_paths(model: Path, k: int) -> list[Path]:
    return [model.with_name(f"{model.stem}.fold{i}of{k}{model.suffix}") for i in range(k)]


def gbm():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)


def crossfit(model: Path, k: int, items: list[tuple[Path, Path]], cache_dir: Path) -> dict:
    """Fit on several dev piles at once, with k page-disjoint folds: fold i's model is fitted on
    the other folds' pages of every pile, so each dev page gets an out-of-fold score
    (apply-oof). The model fitted on all pages (`model`) is the one applied to new piles."""
    Xs, Ys, Fs, Ls, names = [], [], [], [], []
    for pile, compat in items:
        z, X, L = features(pile, compat, cache_dir)
        Y, pages = labels(pile, z)
        Xs.append(X), Ys.append(Y), Ls.append(L), names.append(str(pile))
        Fs.append(np.array([fold_of(p, k) for p in pages]))
        print(f"{pile}: {len(Y)} views, {int(Y.any(1).sum())} with the true successor shortlisted", flush=True)
    res = {"folds": k, "fold_rule": "sha1(page_id)[1] % folds", "piles": names, "oof": {}}
    oof = [np.full(Y.shape, np.nan) for Y in Ys]
    for i, path in enumerate(fold_paths(model, k) + [model]):
        tr = [(F != i) for F in Fs]
        clf = gbm()
        clf.fit(np.concatenate([X[t][L_[t]] for X, L_, t in zip(Xs, Ls, tr)]),
                np.concatenate([Y[t][L_[t]] for Y, L_, t in zip(Ys, Ls, tr)]))
        joblib.dump(clf, path)
        if i < k:
            for X, L_, F, o in zip(Xs, Ls, Fs, oof):
                te = F == i
                o[te] = np.where(L_[te], clf.predict_proba(X[te].reshape(-1, X.shape[-1]))[:, 1].reshape(-1, X.shape[1]), -1)
        print(f"fitted {path}", flush=True)
    for name, X, Y, o in zip(names, Xs, Ys, oof):
        te = Y.any(1)
        r = np.arange(te.sum())
        res["oof"][name] = {"views_with_successor": int(te.sum()),
                            "top1_oof": round(float(Y[te][r, o[te].argmax(1)].mean()), 4),
                            "top1_val": round(float(Y[te][r, X[te][..., 0].argmax(1)].mean()), 4)}
    model.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def main():
    global MODEL
    if sys.argv[1:2] == ["crossfit"]:
        # crossfit <model.joblib> <folds> <pile> <contour.npz> [<pile> <contour.npz> ...] --cache-dir DIR
        k = sys.argv.index("--cache-dir")
        cache_dir = Path(sys.argv[k + 1])
        del sys.argv[k:k + 2]
        rest = sys.argv[4:]
        crossfit(Path(sys.argv[2]), int(sys.argv[3]), [(Path(a), Path(b)) for a, b in zip(rest[::2], rest[1::2])], cache_dir)
        return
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
    out_dir = Path(sys.argv[4]).parent if mode in ("apply", "apply-oof") else compat.parent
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
    if mode == "apply-oof":
        # dev piles only: each view scored by the fold model that did not see its page
        k = json.loads(MODEL.with_suffix(".json").read_text())["folds"]
        _, pages = labels(pile, z)
        F = np.array([fold_of(p_, k) for p_ in pages])
        p = np.zeros((m, K))
        for i, path in enumerate(fold_paths(MODEL, k)):
            clf = joblib_load(path)
            if (F == i).any():
                p[F == i] = clf.predict_proba(X[F == i].reshape(-1, X.shape[-1]))[:, 1].reshape(-1, K)
        p = np.clip(p, 1e-9, 1 - 1e-9)
    else:
        clf = joblib_load(MODEL)
        X = X[..., :clf.n_features_in_]
        p = np.clip(clf.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1], 1e-9, 1 - 1e-9).reshape(m, K)
    new = np.where(L, np.log(p / (1 - p)), -np.inf)
    o = np.argsort(-new, 1)
    idx = np.where(np.isfinite(np.take_along_axis(new, o, 1)), np.take_along_axis(idx, o, 1), -1)
    info = json.loads(str(z["info"])) if "info" in z else {}
    info["rerank"] = str(MODEL) + (" (out-of-fold)" if mode == "apply-oof" else "")
    info["models"] = {**info.get("models", {}), "rerank": record(MODEL)}
    np.savez(sys.argv[4], **{**z, "idx": idx, "val": np.take_along_axis(new, o, 1).astype(np.float32),
                              "info": np.array(json.dumps(info))})
    print(f"re-scored shortlist for {m} views -> {sys.argv[4]}")


if __name__ == "__main__":
    main()

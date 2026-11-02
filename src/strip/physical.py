"""Evidence about strip order that does not come from ink at the cut.

EdgeNet reads ink across the cut; where the cut crosses little or none ("sparse"
and "blank" cuts) it has nothing to read. Channels that do not depend on that ink,
each turned into a per-pair log-likelihood ratio that adds to EdgeNet's llr
(L = llr_edge + sum_k w_k llr_k + logit(1 / (m - 1)), as duplex.combine adds the
back's llr):

  1. contour   Physical fit. The two edges of one cut are the same line (blade
               wander, fibres torn out of one side and left on the other), so strip
               i's bottom contour and strip j's top contour match. Each raw contour
               (per-column paper extent of the deskewed piece) is high-passed
               (minus its Gaussian smoothing, `sigma` px: the strip's own bend and
               deskew residue go), unit-normalised, and correlated over shifts
               |s| <= `window` px along the strip (contour_corr; `segments` > 1 lets
               the alignment drift). The best correlation and its margins over i's
               other successors and j's other predecessors (deep.compat
               calib_features) go through a logistic fitted on dev data. Pairs without
               two usable contours (flat: rectangular crops) get 0.
  2. blade     A worn or nicked blade would mark its slot on every page. Measured
               only (model1_reassembly/physical_tests/blade.py); no pair term.
  3. widths    Blade pitch is fixed, so thickness says little about the neighbour;
               but a page's first and last strips can be partial, and a page's
               factory edge is straight. Per-node "this edge is a page end" posterior
               (end_features, logistic on dev) -> end_llr, added to the node's row
               (bottom edge) and column (top edge): in an open-path TSP a row-wide
               penalty is evidence that the strip ends the chain.
  4. layout    Where a strip sits on its page: per-row ink occupancy (shared text
               lines between neighbours) and a per-strip position estimate from
               strip_layout_features (gradient boosting on dev), as pair features
               (layout_pair_features). Tried on dev only (model1_reassembly/physical_tests/
               layout_dev.py); it did not help and is not part of the combination.

Every fit uses development data only (D3 for the real benchmarks, simulated Serbian
training-side sets for the Serbian ones); runs/physical/README.md has the commands,
settings and results. Contour statistics of simulated sets come from our own
simulator (shredder.py), whose shared tear line is far weaker than on real shreds;
only D2/D3 test the contour channel on real cuts (D1 has no segmented contours).

Frames: pieces are the upright, deskewed strips of pieces.extract (cuts run along
the columns; `top` and `bottom` are the cut edges). With flips, node 2k is piece k
as scanned and 2k + 1 the same piece turned 180°, as features.make_views.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .contract import allows_flips
from .pieces import _background, _edges, _paper_mask, extract

ROW_BINS = 24           # row-ink profile across the strip thickness, resampled to this many bins
OCC_INK = 0.5           # ink level that counts as a dark pixel


# ----------------------------------------------------------------------------- per-piece features

def piece_features(img_rgb: np.ndarray, pid: str = "") -> dict:
    """Contours, thickness and ink layout of one scan, in the frame of pieces.extract."""
    p = extract(img_rgb, pid)
    m = _paper_mask(p.rgb, _background(p.rgb))
    top, bot, _, _ = _edges(m)                                   # raw, unsmoothed: the tear line
    has = m.any(axis=0)
    w = p.width
    dark = (p.ink > OCC_INK).astype(np.float32)
    col = dark.sum(axis=0)                                       # dark px per column (page row)
    # ink across the thickness (page x inside the strip), from the top edge, in ROW_BINS bins
    t0, b0 = int(np.median(top[has])), int(np.median(bot[has]))
    rows = dark[t0:max(b0, t0 + 1)].sum(axis=1)
    rb = np.interp(np.linspace(0, len(rows) - 1, ROW_BINS), np.arange(len(rows)), rows) if len(rows) > 1 \
        else np.zeros(ROW_BINS)
    return {"id": pid, "top": top.astype(np.float32), "bottom": bot.astype(np.float32),
            "valid": has, "thick": float(np.median((bot - top)[has])) if has.any() else 0.0,
            "length": int(has.sum()), "col_ink": col.astype(np.float32), "row_ink": rb.astype(np.float32),
            "ink": float(dark.sum() / max(1.0, ((bot - top)[has]).sum())),
            "rough_top": p.top_roughness, "rough_bottom": p.bottom_roughness}


def _one(args) -> dict:
    pid, path = args
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1]
    return piece_features(np.ascontiguousarray(img), pid)


def extract_features(dataset: Path, cache: Path | None = None, workers: int = 4) -> dict:
    """Per-piece features of a dataset in manifest order, padded to the longest strip
    (nan contours, zero ink past a strip's end). Cached as npz; a cache whose ids are not
    the manifest's raises (name caches with strip.dscache.cache_file)."""
    if cache is not None and Path(cache).exists():
        from .dscache import check_ids
        f = dict(np.load(cache))
        check_ids(f["ids"], dataset, cache)
        return f
    man = json.loads((Path(dataset) / "manifest.json").read_text())
    jobs = [(e["id"], Path(dataset) / e["file"]) for e in man["pieces"]]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_one, jobs, chunksize=8))
    n, W = len(rows), max(len(r["top"]) for r in rows)
    out = {"ids": np.array([r["id"] for r in rows]),
           "top": np.full((n, W), np.nan, np.float32), "bottom": np.full((n, W), np.nan, np.float32),
           "col_ink": np.zeros((n, W), np.float32), "row_ink": np.stack([r["row_ink"] for r in rows]),
           "flips": np.array(allows_flips(man))}
    for k, r in enumerate(rows):
        v = r["valid"]
        out["top"][k, :len(v)] = np.where(v, r["top"], np.nan)
        out["bottom"][k, :len(v)] = np.where(v, r["bottom"], np.nan)
        out["col_ink"][k, :len(v)] = r["col_ink"]
    for key in ("thick", "length", "ink", "rough_top", "rough_bottom"):
        out[key] = np.array([r[key] for r in rows], np.float32)
    if cache is not None:
        from .dscache import savez_atomic
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        savez_atomic(cache, **out)
    return out


def views(f: dict, flips: bool) -> dict:
    """Per-node features: the pieces, or with flips 2n views (2k as scanned, 2k + 1
    turned 180°: edges trade places and mirror, contours change sign)."""
    if not flips:
        return f
    n, W = f["top"].shape
    out = {"ids": np.repeat(f["ids"], 2)}
    length = f["length"].astype(int)

    def rev(a):            # reverse each row within its own length, padding stays at the end
        r = np.full_like(a, np.nan if a.dtype.kind == "f" and np.isnan(a).any() else 0)
        for k in range(n):
            r[k, :length[k]] = a[k, :length[k]][::-1]
        return r

    top, bot, col = f["top"], f["bottom"], f["col_ink"]
    pairs = {"top": (top, -rev(bot)), "bottom": (bot, -rev(top)), "col_ink": (col, rev(col)),
             "row_ink": (f["row_ink"], f["row_ink"][:, ::-1]),
             "rough_top": (f["rough_top"], f["rough_bottom"]), "rough_bottom": (f["rough_bottom"], f["rough_top"])}
    for k, (a, b) in pairs.items():
        out[k] = np.stack([a, b], axis=1).reshape(2 * n, *a.shape[1:])
    for k in ("thick", "length", "ink"):
        out[k] = np.repeat(f[k], 2)
    out["flips"] = np.array(True)
    return out


# ----------------------------------------------------------------------------- 1. contour fit

def highpass(c: np.ndarray, sigma: float, trim: int = 8) -> np.ndarray:
    """Each contour minus its Gaussian-smoothed self, nan gaps filled, `trim` px at
    either end dropped (ragged page ends), zero-mean, unit norm; zeros where invalid."""
    n, W = c.shape
    out = np.zeros((n, W), np.float32)
    for k in range(n):
        v = np.isfinite(c[k])
        idx = np.where(v)[0]
        if len(idx) < 4 * trim + 10:
            continue
        lo, hi = idx[0], idx[-1] + 1
        x = np.interp(np.arange(lo, hi), idx, c[k, idx])
        r = x - gaussian_filter1d(x, sigma, mode="nearest")
        r[:trim] = 0
        r[-trim:] = 0
        r = np.clip(r - r[trim:-trim].mean(), -6 * sigma, 6 * sigma)   # a notch is evidence, not the whole score
        r[:trim] = 0
        r[-trim:] = 0
        nrm = np.linalg.norm(r)
        if nrm > 1e-6:
            out[k, lo:hi] = r / nrm
    return out


def contour_corr(bottom_hp: np.ndarray, top_hp: np.ndarray, windows, segments: int = 1,
                 threads: int | None = None) -> dict[int, np.ndarray]:
    """C[i, j] = sum over `segments` equal pieces of the strip length of
    max_{|s| <= w} sum_x b_i(x) t_j(x + s), for every w in `windows` (unit-norm signals:
    with one segment, the best correlation over shifts). Segments let the alignment
    drift along the strip (stretch, wander)."""
    import torch
    if threads:
        torch.set_num_threads(threads)
    B = torch.from_numpy(np.ascontiguousarray(bottom_hp))
    T = torch.from_numpy(np.ascontiguousarray(top_hp))
    n, W = B.shape
    edges = np.linspace(0, W, segments + 1).astype(int)
    best = [torch.full((n, n), -1.0) for _ in range(segments)]
    out = {}
    for w in range(max(windows) + 1):
        for s in ([0] if w == 0 else [w, -w]):
            for g in range(segments):
                lo, hi = edges[g], edges[g + 1]
                tlo, thi = max(0, lo + s), min(W, hi + s)       # t index range for b[lo:hi] shifted by s
                blo, bhi = tlo - s, thi - s
                if bhi - blo < 8:
                    continue
                best[g] = torch.maximum(best[g], B[:, blo:bhi] @ T[:, tlo:thi].T)
        if w in windows:
            out[w] = sum(torch.clamp(b, min=-1.0) for b in best).numpy().copy()
    return out


def contour_scores(f: dict, sigma: float, window: int, segments: int = 1) -> np.ndarray:
    return contour_corr(highpass(f["bottom"], sigma), highpass(f["top"], sigma), [window], segments)[window]


# ----------------------------------------------------------------------------- calibration helpers

def pair_features(S: np.ndarray, flips: bool) -> np.ndarray:
    """(m, m, 4): score, margin over i's best other successor, over j's best other
    predecessor, z-score in row i (as deep.compat.calib_features)."""
    from .deep.compat import calib_features
    return calib_features(S, flips)


def fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, C: float = 1.0) -> dict:
    """Weighted logistic regression on standardised features; pi = the weighted base
    rate, so apply_logistic returns a likelihood ratio free of it."""
    from sklearn.linear_model import LogisticRegression
    w = np.ones(len(y)) if w is None else w
    mu, sd = X.mean(0), X.std(0) + 1e-9
    lr = LogisticRegression(C=C, max_iter=5000)
    lr.fit((X - mu) / sd, y, sample_weight=w / w.mean())
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": lr.coef_[0].tolist(), "b": float(lr.intercept_[0]),
            "pi": float((w * y).sum() / w.sum())}


def apply_logistic(X: np.ndarray, cal: dict) -> np.ndarray:
    """llr = logit(posterior) - logit(base rate the fit saw)."""
    z = ((X - np.array(cal["mu"], np.float32)) / np.array(cal["sd"], np.float32)) @ np.array(cal["w"], np.float32)
    return z + cal["b"] - np.log(cal["pi"] / (1 - cal["pi"]))


# ----------------------------------------------------------------------------- truth, fitting data

def positives(gt, ids: list[str], flips: bool, kinds: bool = False):
    """Node pairs (i, j) that are true joins: j directly follows i on a page (true_pairs,
    pairs across a dropped piece included). With flips both the upright join and its
    mirror (rot j above rot i). With kinds, also each pair's cut kind."""
    from .evaluate import true_pairs
    pos = {p: k for k, p in enumerate(ids)}
    I, J, K = [], [], []
    for (a, b), kind in true_pairs(gt).items():
        if a not in pos or b not in pos:
            continue
        if flips:
            ua, ub = 2 * pos[a] + int(gt.pieces[a].flipped), 2 * pos[b] + int(gt.pieces[b].flipped)
            I += [ua, ub ^ 1]; J += [ub, ua ^ 1]; K += [(a, b, kind)] * 2
        else:
            I.append(pos[a]); J.append(pos[b]); K.append((a, b, kind))
    out = (np.array(I, np.int64), np.array(J, np.int64))
    return (*out, K) if kinds else out


def sample_pairs(m: int, I: np.ndarray, J: np.ndarray, n_neg: int, rng, flips: bool = False,
                 hard: np.ndarray | None = None, n_hard: int = 0):
    """All positives, `n_neg` random negatives and `n_hard` negatives among each row's
    top candidates of `hard` (a score matrix). Returns (i, j, y, weight): negatives
    weighted so the weighted base rate is the true one."""
    pos = set(zip(I.tolist(), J.tolist()))
    ii = rng.integers(0, m, n_neg * 2)
    jj = rng.integers(0, m, n_neg * 2)
    ok = (ii != jj) & ((ii ^ 1) != jj if flips else True)
    ok &= np.array([(a, b) not in pos for a, b in zip(ii.tolist(), jj.tolist())])
    ii, jj = ii[ok][:n_neg], jj[ok][:n_neg]
    n_tot_neg = m * (m - 1) - (m if flips else 0) - len(I)
    w_rand = n_tot_neg / max(len(ii), 1)
    hi, hj, hw = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    if hard is not None and n_hard:
        # hard negatives are part of the population too; mark them with weight 1 and
        # leave the random ones to cover the rest (a slight double count, ignored)
        A = hard.copy()
        np.fill_diagonal(A, -np.inf)
        k = max(1, n_hard // m)
        top = np.argpartition(-A, k, axis=1)[:, :k]
        hi = np.repeat(np.arange(m), k)
        hj = top.ravel()
        ok = np.array([(a, b) not in pos and a != b for a, b in zip(hi.tolist(), hj.tolist())])
        hi, hj = hi[ok], hj[ok]
        hw = np.ones(len(hi))
    i = np.concatenate([I, ii, hi])
    j = np.concatenate([J, jj, hj])
    y = np.concatenate([np.ones(len(I)), np.zeros(len(ii)), np.zeros(len(hi))])
    w = np.concatenate([np.ones(len(I)), np.full(len(ii), w_rand), hw])
    return i, j, y, w


# ----------------------------------------------------------------------------- 3. widths: page ends

def end_features(f: dict, side: str) -> np.ndarray:
    """(m, 4) per-node features of one cut edge ("top" or "bottom") for telling a
    page's factory edge from a blade cut: roughness of the edge, rms of its high-passed
    contour, thickness relative to the set's median (partial first/last strips), and
    the other edge's roughness (a strip is cut on at least one side)."""
    other = "bottom" if side == "top" else "top"
    hp = []
    for c in f[side]:
        x = c[np.isfinite(c)][8:-8]
        hp.append(np.std(x - gaussian_filter1d(x, 8, mode="nearest")) if len(x) > 50 else 0.0)
    thick = f["thick"] / max(np.median(f["thick"]), 1.0)
    return np.stack([np.log(f[f"rough_{side}"] + 0.05), np.log(np.array(hp) + 0.05),
                     np.minimum(thick, 1.5), np.log(f[f"rough_{other}"] + 0.05)], axis=1).astype(np.float32)


def end_labels(gt, ids_nodes: list[str], flips: bool, side: str, node_flip=None) -> np.ndarray:
    """Is this node's `side` edge the page's edge (ground truth, dev sets only)."""
    out = []
    for k, p in enumerate(ids_nodes):
        t = gt.pieces[p]
        up = (k % 2 == int(t.flipped)) if flips else True      # this node is the upright view
        s = side if up else ("bottom" if side == "top" else "top")
        out.append((t.top_edge if s == "top" else t.bottom_edge) == "page_edge")
    return np.array(out)


def end_llr(p_end: np.ndarray, q: float) -> np.ndarray:
    """Per-node llr for "this node's edge is a cut that meets the candidate partner"
    against "it is not a true join": a true join needs a cut edge; a false one has a page
    edge with the base rate q. p_end: posterior that the edge is a page edge (fitted with
    base rate q). llr = log P(f | cut) - log(q P(f | edge) + (1 - q) P(f | cut))."""
    p = np.clip(p_end, 1e-6, 1 - 1e-6)
    r = (p / q) / ((1 - p) / (1 - q))            # P(f | edge) / P(f | cut)
    return -np.log(q * r + (1 - q))


# ----------------------------------------------------------------------------- 4. layout

OCC_CELL = 16           # px of strip length per occupancy cell (a text line is 2-3 cells)


def occupancy(f: dict, cell: int = OCC_CELL, min_dark: float = 6.0) -> np.ndarray:
    """(m, cells) bool: which page rows (cells along the strip) carry ink in this strip."""
    m, W = f["col_ink"].shape
    nc = W // cell
    c = f["col_ink"][:, :nc * cell].reshape(m, nc, cell).sum(axis=2)
    return c >= min_dark


def strip_layout_features(f: dict, occ: np.ndarray) -> np.ndarray:
    """(m, k) per-strip features of where the strip may sit on its page: amount of ink,
    share of page rows with ink, where the inked rows start and end along the page,
    number of inked runs (text lines), the ink profile across the strip thickness
    (line starts and ends sit inside the strip), thickness and edge roughness."""
    m, nc = occ.shape
    ncell = np.maximum(f["length"] / OCC_CELL, 1)
    frac = occ.sum(1) / ncell
    any_ = occ.any(1)
    first = np.where(any_, occ.argmax(1) / ncell, -1)
    last = np.where(any_, (nc - 1 - occ[:, ::-1].argmax(1)) / ncell, -1)
    runs = (np.diff(occ.astype(np.int8), axis=1) == 1).sum(1) + occ[:, 0]
    ri = f["row_ink"]
    prof = ri / (ri.sum(1, keepdims=True) + 1e-6)
    lo, hi = prof[:, :8].sum(1), prof[:, -8:].sum(1)
    thick = f["thick"] / max(np.median(f["thick"]), 1.0)
    return np.column_stack([np.log(f["ink"] + 1e-4), frac, first, last, np.log1p(runs), lo, hi, lo - hi,
                            np.log1p(ri.sum(1)), thick, np.log(f["rough_top"] + 0.05),
                            np.log(f["rough_bottom"] + 0.05), prof[:, ::3]]).astype(np.float32)


def layout_pair_features(occ: np.ndarray, u: np.ndarray, dilate: int = 1) -> np.ndarray:
    """(m, m, 8) features of i -> j from page-row occupancy and position estimates u:
    log shared inked rows (j's rows dilated by `dilate` cells for misalignment), log
    rows only in i, only in j, Jaccard, u_j - u_i, |u_j - u_i|, and whether i or j has
    no ink at all."""
    o = occ.astype(np.float32)
    od = o.copy()
    for d in range(1, dilate + 1):
        od[:, d:] = np.maximum(od[:, d:], o[:, :-d])
        od[:, :-d] = np.maximum(od[:, :-d], o[:, d:])
    both = o @ od.T
    n = o.sum(1)
    only_i = np.maximum(n[:, None] - both, 0)
    only_j = np.maximum(n[None, :] - od @ o.T, 0)
    jac = both / np.maximum(n[:, None] + n[None, :] - both, 1)
    du = u[None, :] - u[:, None]
    e_i = np.broadcast_to((n == 0)[:, None], both.shape)
    e_j = np.broadcast_to((n == 0)[None, :], both.shape)
    return np.stack([np.log1p(both), np.log1p(only_i), np.log1p(only_j), jac, du, np.abs(du),
                     e_i, e_j], axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------- fit on dev, apply anywhere

def contour_rms(c: np.ndarray, sigma: float, trim: int = 8) -> np.ndarray:
    """rms (px) of each high-passed contour: a blade cut through paper has fibre
    roughness, a rectangular crop (S-MARQUES) is flat up to JPEG noise."""
    out = np.zeros(len(c))
    for k, x in enumerate(c):
        x = x[np.isfinite(x)][trim:-trim]
        if len(x) > 50:
            out[k] = np.std(x - gaussian_filter1d(x, sigma, mode="nearest"))
    return out


def contour_matrix(f: dict, sigma: float, window: int, segments: int = 1, flips: bool = False,
                   min_rms_px: float = 0.0):
    """Raw contour score C (m, m) and a mask of pairs where both contours exist: not
    flat, and with at least min_rms_px of high-passed roughness (rectangular crops,
    as in S-MARQUES, have no cut contour; unit-normalising their JPEG noise would
    manufacture evidence)."""
    bh, th = highpass(f["bottom"], sigma), highpass(f["top"], sigma)
    C = contour_corr(bh, th, [window], segments)[window]
    vb = (np.abs(bh).sum(1) > 0) & (contour_rms(f["bottom"], sigma) >= min_rms_px)
    vt = (np.abs(th).sum(1) > 0) & (contour_rms(f["top"], sigma) >= min_rms_px)
    ok = vb[:, None] & vt[None, :]
    if flips:
        from .deep.compat import symmetrize_views
        C = symmetrize_views(C)
    return C, ok


def fit_contour(f: dict, I: np.ndarray, J: np.ndarray, flips: bool, sigma: float, window: int,
                segments: int = 1, n_neg: int = 300_000, seed: int = 0) -> dict:
    C, ok = contour_matrix(f, sigma, window, segments, flips)
    X = pair_features(np.where(ok, C, 0), flips)
    si, sj, sy, sw = sample_pairs(len(C), I, J, n_neg, np.random.default_rng(seed), flips)
    keep = ok[si, sj]
    cal = fit_logistic(X[si[keep], sj[keep]], sy[keep], sw[keep])
    return {"sigma": sigma, "window": window, "segments": segments, **cal}


def contour_llr(f: dict, cal: dict, flips: bool, min_rms_px: float | None = None) -> np.ndarray:
    """Contour llr; pairs without two usable contours get 0. min_rms_px overrides the
    calibration's gate (absent in the first frozen calibrations: no gate)."""
    gate = cal.get("min_rms_px", 0.0) if min_rms_px is None else min_rms_px
    C, ok = contour_matrix(f, cal["sigma"], cal["window"], cal["segments"], flips, gate)
    llr = apply_logistic(pair_features(np.where(ok, C, 0), flips), cal)
    return np.where(ok, llr, 0.0)


def fit_ends(f: dict, gt, nodes: list[str], flips: bool) -> dict:
    out = {}
    for side in ("top", "bottom"):
        y = end_labels(gt, nodes, flips, side).astype(float)
        out[side] = fit_logistic(end_features(f, side), y)
    return out


def ends_llr(f: dict, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-node llr of its bottom edge (add to its row) and its top edge (its column)."""
    res = []
    for side in ("bottom", "top"):
        c = cal[side]
        pe = 1 / (1 + np.exp(-(apply_logistic(end_features(f, side), c) + np.log(c["pi"] / (1 - c["pi"])))))
        res.append(end_llr(pe, c["pi"]))
    return res[0], res[1]


def combine(z: dict, terms: list[np.ndarray], weights: list[float] | None = None) -> dict:
    """EdgeNet compat (npz fields) plus channel llr terms: llr = llr_edge + sum w_k term_k,
    L = llr + logit(1 / (m - 1)), diagonals (and with flips the mirror of a node itself)
    kept at -1e4. Returns a new dict in the compat layout."""
    m = len(z["llr"])
    llr = z["llr"].astype(np.float64).copy()
    for k, t in enumerate(terms):
        llr += (1.0 if weights is None else weights[k]) * t
    q = 1.0 / max(m - 1, 2)
    L = llr + np.log(q / (1 - q))
    np.fill_diagonal(llr, -1e4)
    np.fill_diagonal(L, -1e4)
    out = {k: z[k] for k in ("ids", "views_flipped", "flips") if k in z}
    out["model"] = np.array(str(z["model"]) + "+physical")
    out["llr"], out["L"] = llr.astype(np.float32), L.astype(np.float32)
    out["S_edge"] = z["S_edge"]
    return out

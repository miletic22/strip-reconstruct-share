"""Compatibility for large piles: exact scores for a shortlist of candidates only.

    python -m strip.scale <dataset_dir> <out.npz> [--k 48] [--sample 48]

deep.compat scores every ordered pair with the full piecewise alignment, which is
O(m^2) in time and memory (m nodes; 2n views when flips are possible): about 75
minutes and 3 GB for 10,000 strips with flips, and days for 100,000. Here:

  1. shortlist   every node's edge embeddings pooled to EMB_POOL px; a coarse
                 rigid-shift inner product (|shift| <= max_shift, in pooled steps)
                 against all nodes, streamed in row blocks so memory stays
                 O(block * m); the k best successors per node are kept, and the
                 mirror of every candidate (rot j above rot i) is added
  2. exact       the same EdgeNet piecewise-aligned score as deep.compat, for the
                 candidate pairs only, averaged with the mirrored contact when
                 flips are possible (as compat.symmetrize_views does)
  3. calibrate   the calibration of deep.compat.calib_features: score, margin over
                 the best other successor of i, over the best other predecessor of
                 j (both over candidates, where the best ones are), and the z-score
                 within row i, with the row mean and sd estimated from `sample`
                 random exact scores per row. L = llr + logit(1 / (m - 1)) as in
                 the dense file.

Writes ids, views_flipped, flips, idx (m, K) candidate successors (-1 padding),
val (m, K) calibrated log-odds, descending, S_cand (raw scores), and timings. Load
with global_solve.Compat.from_topk(idx, val, flips=flips).

Bands and embeddings are padded to a common length. A pile whose few strips are much
longer than the rest (over LONG x the median) keeps those apart at their own length,
so the rest are not padded to them (300 strips of 13,000 px among 11,000 of 3,600
asked for over 40 GB); positions past a strip's end are zero, so the scores are those of
everything padded to the longest (to float rounding in pairs with a long strip).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .contract import allows_flips, load_manifest
from .deep.bands import piece_bands, stack_bands
from .deep.compat import EMB_POOL, load_calibration, logit, reverse_bands
from .deep.model import STRIDE
from .deep.train import device, load_edgenet, to_dev
from .pieces import load_dataset
from .weights import record

LONG = 1.5          # strips longer than LONG x the median length are embedded apart
MARGIN = 64         # px of zeros kept past the longest of the others (the EdgeNet's reach is ~26 px)


@torch.no_grad()
def embed_half(net, top: np.ndarray, bot: np.ndarray, width: np.ndarray, dev, pad: int, batch: int = 48,
               rows: np.ndarray | None = None, m: int | None = None):
    """train.embed_full, stored in float16 into preallocated tensors (no concatenation
    copies; ~2.5 GB per side for 21,000 views instead of 4.6 GB, doubled while joining).
    The top embeddings come back already padded by `pad` positions at both ends, the
    layout pair_scores needs; et = et_pad[:, pad:-pad]. With `rows`, view i is stored
    in row rows[i] of m rows (the others stay zero)."""
    net.eval()
    n, r, w = top.shape
    rows = np.arange(n) if rows is None else rows
    m = n if m is None else m
    w4 = (w + STRIDE - 1) // STRIDE * STRIDE
    et_pad = eb = None
    for i in range(0, n, batch):
        t = torch.zeros((min(batch, n - i), r, w4), device=dev)
        b = torch.zeros_like(t)
        t[:, :, :w] = to_dev(top[i:i + batch], dev)
        b[:, :, :w] = to_dev(bot[i:i + batch], dev)
        a, c = net.embed(t, b)
        P = a.shape[1]
        live = (torch.arange(P, device=dev)[None, :] * STRIDE
                < torch.as_tensor(width[i:i + batch], device=dev)[:, None]).float()[:, :, None]
        if eb is None:
            eb = torch.zeros((m, P, a.shape[2]), dtype=torch.float16, device=dev)
            et_pad = torch.zeros((m, P + 2 * pad, a.shape[2]), dtype=torch.float16, device=dev)
        ri = torch.as_tensor(rows[i:i + len(a)], device=dev)
        et_pad[ri, pad:pad + P] = (a * live).half()
        eb[ri] = (c * live).half()
    return et_pad, eb


def pooled(x: torch.Tensor, length: int | None = None) -> torch.Tensor:
    """Embeddings averaged over EMB_POOL px, after padding them with zeros to `length` positions."""
    pool = EMB_POOL // STRIDE
    pad = 0 if length is None else length - x.shape[1]
    return torch.cat([F.avg_pool1d(F.pad(c.float(), (0, 0, 0, pad)).transpose(1, 2), pool, pool).transpose(1, 2).half()
                      for c in x.split(2048)])


@torch.no_grad()
def shortlist(eb: torch.Tensor, et: torch.Tensor, k: int, max_shift_px: int = 160,
              block: int = 1024, flips: bool = False) -> np.ndarray:
    """(m, k) best successors of each node by a coarse shifted inner product of pooled
    embeddings; never the node itself nor (with flips) its own other view."""
    return shortlist_pooled(pooled(eb), pooled(et), k, max_shift_px, block, flips)


@torch.no_grad()
def shortlist_pooled(a: torch.Tensor, b: torch.Tensor, k: int, max_shift_px: int = 160,
                     block: int = 1024, flips: bool = False) -> np.ndarray:
    """shortlist, from the pooled bottom (a) and top (b) embeddings, (m, Q, D)."""
    m, q, d = a.shape
    k = min(k, m - (2 if flips else 1))         # a small pile has fewer candidates than k
    ms = max_shift_px // EMB_POOL
    bp = F.pad(b, (0, 0, ms, ms))
    af = a.reshape(m, q * d)
    out = np.empty((m, k), np.int64)
    rows = torch.arange(m, device=a.device)
    outer = 4 * block
    for o in range(0, m, outer):
        # the running best over shifts for `outer` rows only, (outer, m) float16, not (m, m);
        # one shifted copy of the tops at a time (all 2 * ms + 1 at once is ~12 GB at 21k views)
        best = torch.full((min(outer, m - o), m), -torch.inf, device=a.device, dtype=torch.float16)
        for s in range(-ms, ms + 1):
            sh = bp[:, ms + s:ms + s + q].reshape(m, q * d)
            for i in range(o, min(o + outer, m), block):
                torch.maximum(best[i - o:i - o + block], af[i:i + block] @ sh.T, out=best[i - o:i - o + block])
            del sh
        for i in range(o, min(o + outer, m), block):
            bl = best[i - o:i - o + block].float()
            r = rows[i:i + block]
            bl[torch.arange(len(r)), r] = -torch.inf
            if flips:
                bl[torch.arange(len(r)), r ^ 1] = -torch.inf
            out[i:i + block] = bl.topk(k, dim=1).indices.cpu().numpy()
        del best
    return out


@torch.no_grad()
def pair_scores(eb: torch.Tensor, et_pad: torch.Tensor, I: np.ndarray, J: np.ndarray, max_shift: int = 40,
                seg: int = 128, slack: int = 4, batch: int = 128) -> np.ndarray:
    """model.aligned_scores for the listed pairs only (j directly below i); et_pad is
    the top embeddings padded by max_shift positions at both ends (embed_half).
    One batched product a @ b^T per pair gives every position against every shifted
    position; the shift-s products are its diagonals, read with a strided view. Same
    numbers as a loop over shifts (float32), about 5x faster on MPS."""
    return _pair_scores(lambda ii, jj: (eb[ii].float(), et_pad[jj].float()), eb.shape[1], eb.device, I, J,
                        max_shift, seg, slack, batch)


def _pair_scores(fetch, p: int, dev, I: np.ndarray, J: np.ndarray, max_shift: int, seg: int, slack: int,
                 batch: int) -> np.ndarray:
    """pair_scores, with fetch(ii, jj) giving the (B, p, D) bottom and (B, p + 2 max_shift, D)
    top embeddings of a batch, float32."""
    nseg = (p + seg - 1) // seg
    ns = 2 * max_shift + 1
    W = p + 2 * max_shift
    out = np.empty(len(I), np.float64)
    for s0 in range(0, len(I), batch):
        ii = torch.as_tensor(I[s0:s0 + batch], device=dev)
        jj = torch.as_tensor(J[s0:s0 + batch], device=dev)
        a, b = fetch(ii, jj)                                             # (B, P, D), (B, P + 2m, D)
        M = torch.bmm(a, b.transpose(1, 2)).contiguous()                 # (B, P, P + 2m)
        B = len(ii)
        prod = M.as_strided((B, p, ns), (p * W, W + 1, 1))               # prod[., t, k] = M[., t, t + k]
        prod = F.pad(prod, (0, 0, 0, nseg * seg - p))
        sc = prod.reshape(B, nseg, seg, ns).sum(2)
        loc = F.max_pool1d(sc.reshape(-1, 1, ns), 2 * slack + 1, 1, slack).reshape(sc.shape)
        out[s0:s0 + B] = loc.sum(1).max(1).values.float().cpu().numpy()
    return out


def calibrated(S_cand: np.ndarray, idx: np.ndarray, mu: np.ndarray, sd: np.ndarray, cal: dict,
               m: int) -> np.ndarray:
    """Calibrated log-odds L for the candidate pairs (compat.calib_features over candidates)."""
    ok = idx >= 0
    S = np.where(ok, S_cand, -np.inf)
    o = np.argsort(-S, axis=1)
    first, v1 = o[:, 0], np.take_along_axis(S, o[:, :1], 1)[:, 0]
    v2 = np.take_along_axis(S, o[:, 1:2], 1)[:, 0]
    col_pos = np.arange(S.shape[1])[None, :]
    row_o = np.where(col_pos == first[:, None], v2[:, None], v1[:, None])
    # best and second-best predecessor of every node, over all candidate entries
    best1, best2, arg1 = np.full(m, -np.inf), np.full(m, -np.inf), np.full(m, -1)
    r, c = np.nonzero(ok)
    for i, j, s in sorted(zip(r, idx[r, c], S[r, c]), key=lambda t: -t[2]):
        if s > best1[j]:
            best1[j], arg1[j] = s, i
        elif s > best2[j]:
            best2[j] = s
    rows = np.repeat(np.arange(len(idx))[:, None], idx.shape[1], 1)
    jj = np.maximum(idx, 0)
    col_o = np.where(arg1[jj] == rows, best2[jj], best1[jj])
    feats = np.stack([S, S - row_o, S - col_o, (S - mu[:, None]) / sd[:, None]], -1)
    feats = np.where(np.isfinite(feats), feats, 0)
    Fz = (feats - np.array(cal["mu"])) / np.array(cal["sd"])
    llr = Fz @ np.array(cal["w"]) + cal["b"] - logit(cal["pi"])
    L = llr + logit(1.0 / max(m - 1, 2))
    return np.where(ok, L, -np.inf).astype(np.float32)


def pile_map(val: np.ndarray, pc: dict, m: int) -> np.ndarray:
    """Size correction fitted on dev piles (large_piles/edge_pile_cal.py): the log-odds of a
    calibration fitted on sets of about 600 strips, refitted at pile scale as
    a * L + b + c * log(m - 1) for m views. Increasing in L, so no list changes order."""
    return np.where(np.isfinite(val), pc["a"] * val + pc["b"] + pc["c"] * np.log(max(m - 1, 2)), -np.inf).astype(np.float32)


def flip_views(top: np.ndarray, bot: np.ndarray, width: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bands of every piece and of the piece turned 180° (view 2i, 2i + 1, the order of
    features.make_views): the turned view's top band is the bottom band read from the
    other end (compat.reverse_bands), so no rotated copy of any strip is made."""
    n, r, w = top.shape
    T, B = np.empty((2 * n, r, w), np.uint8), np.empty((2 * n, r, w), np.uint8)
    T[0::2], B[0::2] = top, bot
    T[1::2], B[1::2] = reverse_bands(bot, width), reverse_bands(top, width)
    return T, B, np.repeat(width, 2)


def length_groups(pb: list[tuple[np.ndarray, np.ndarray]], flips: bool):
    """Per-strip bands -> compute's bands: one stack (flip_views with flips), or, when some strips
    are over LONG x the median length, the others stacked to their own longest plus MARGIN px and
    the long ones apart, each with its view numbers."""
    w = np.array([t.shape[1] for t, _ in pb])
    long_ = w > LONG * np.median(w)
    wcommon = int(w[~long_].max()) + MARGIN if long_.any() else 0
    if not long_.any() or wcommon >= w.max():
        bands = stack_bands(pb)
        return flip_views(*bands) if flips else bands
    out = []
    for sel, wmax in ((~long_, wcommon), (long_, None)):
        p = np.flatnonzero(sel)
        b = stack_bands([pb[i] for i in p], wmax)
        out.append((np.stack([2 * p, 2 * p + 1], 1).ravel() if flips else p, flip_views(*b) if flips else b))
    return out


def compute(bands, edgenet, cal: dict, flips: bool, k: int = 48, sample: int = 48, dev=None,
            seed: int = 0) -> dict:
    """bands: (top, bot, width) of every node (deep.bands.stack_bands; flip_views with flips),
    or [(views, (top, bot, width)), (long views, (top, bot, width))] for a pile split by length
    (length_groups): the views numbered as in one stack, the long ones kept at their own length."""
    dev = dev or device()
    t = {}
    t0 = time.time()
    groups = [(None, bands)] if isinstance(bands, tuple) else bands
    m = sum(len(g[1][0]) for g in groups)
    (_, (top, bot, width)), long_ = groups[0], groups[1:]
    rows = groups[0][0]
    et_pad, eb = embed_half(edgenet, top, bot, width, dev, pad=40, rows=rows, m=m)
    et = et_pad[:, 40:-40]
    k = min(k, m - (2 if flips else 1))
    if long_:
        lv, (ltop, lbot, lwidth) = long_[0]
        etl_pad, ebl = embed_half(edgenet, ltop, lbot, lwidth, dev, pad=40)
        is_long = torch.zeros(m, dtype=torch.bool, device=dev)
        is_long[torch.as_tensor(lv, device=dev)] = True
        lrow = torch.full((m,), -1, dtype=torch.long, device=dev)
        lrow[torch.as_tensor(lv, device=dev)] = torch.arange(len(lv), device=dev)
    t["embed"] = time.time() - t0
    t0 = time.time()
    if long_:                    # pooled at the long length, as one stack padded to the longest would be
        q_len = ebl.shape[1]
        a, b = pooled(eb, q_len), pooled(et, q_len)
        a[torch.as_tensor(lv, device=dev)] = pooled(ebl)
        b[torch.as_tensor(lv, device=dev)] = pooled(etl_pad[:, 40:-40])
        idx = shortlist_pooled(a, b, k, flips=flips)
        del a, b
    else:
        idx = shortlist(eb, et, k, flips=flips)
    t["shortlist"] = time.time() - t0
    # candidate set closed under mirroring, plus a random row sample for the row z-score
    rows = np.repeat(np.arange(m), k)
    pairs = set(zip(rows.tolist(), idx.ravel().tolist()))
    if flips:
        pairs |= {(j ^ 1, i ^ 1) for i, j in pairs}
    rng = np.random.default_rng(seed)
    samp_j = rng.integers(0, m, size=(m, sample))
    samp = {(i, int(j)) for i in range(m) for j in samp_j[i] if j != i and not (flips and j == i ^ 1)}
    allp = pairs | samp
    if flips:
        allp |= {(j ^ 1, i ^ 1) for i, j in allp}
    allp = np.array(sorted(allp), np.int64)
    t0 = time.time()
    if long_:
        # pairs of two common-length views at their length; pairs with a long view at the long
        # length, the common view's embeddings read with zeros past its end
        pl, ps = ebl.shape[1], eb.shape[1]
        L = is_long.cpu().numpy()
        both = ~L[allp[:, 0]] & ~L[allp[:, 1]]
        raw = np.empty(len(allp))
        raw[both] = pair_scores(eb, et_pad, allp[both, 0], allp[both, 1])

        def fetch(ii, jj):
            a = torch.zeros((len(ii), pl, eb.shape[2]), device=dev)
            b = torch.zeros((len(jj), pl + 80, eb.shape[2]), device=dev)
            li, lj = is_long[ii], is_long[jj]
            a[~li, :ps] = eb[ii[~li]].float()
            a[li] = ebl[lrow[ii[li]]].float()
            b[~lj, :ps + 80] = et_pad[jj[~lj]].float()
            b[lj] = etl_pad[lrow[jj[lj]]].float()
            return a, b

        # 16 pairs a batch: one batch of 128 at the long length is a 5 GB product (the batch size
        # changes only float rounding: raw scores within 2e-7 relative, the same candidate lists)
        raw[~both] = _pair_scores(fetch, pl, dev, allp[~both, 0], allp[~both, 1], 40, 128, 4, 16)
        t["pairs_long"] = int((~both).sum())
    else:
        raw = pair_scores(eb, et_pad, allp[:, 0], allp[:, 1])
    t["exact"] = time.time() - t0
    score = dict(zip(map(tuple, allp.tolist()), raw))
    if flips:
        score = {(i, j): (v + score[(j ^ 1, i ^ 1)]) / 2 for (i, j), v in score.items()}
    # final candidate lists: shortlist plus mirrors, each row cut to its `cap` best exact
    # scores (mirroring alone gives "hub" strips thousands of entries, and padding every
    # row to the longest one blew memory up to many GB at 10k strips)
    succ = [[] for _ in range(m)]
    for i, j in pairs:
        succ[i].append(j)
    cap = 2 * k
    succ = [sorted(s, key=lambda j, i=i: -score[(i, j)])[:cap] for i, s in enumerate(succ)]
    K = max(len(s) for s in succ)
    cidx = np.full((m, K), -1, np.int64)
    S_cand = np.full((m, K), -np.inf)
    for i, s in enumerate(succ):
        cidx[i, :len(s)] = s
        S_cand[i, :len(s)] = [score[(i, j)] for j in s]
    zs = [[score[(i, int(j))] for j in samp_j[i] if (i, int(j)) in score] for i in range(m)]
    mu = np.array([np.mean(z) for z in zs])
    sd = np.array([np.std(z) for z in zs]) + 1e-6
    val = calibrated(S_cand, cidx, mu, sd, cal["edge"], m)
    if "pile" in cal:
        val = pile_map(val, cal["pile"], m)
    o = np.argsort(-val, axis=1, kind="stable")
    cidx, val, S_cand = (np.take_along_axis(x, o, 1) for x in (cidx, val, S_cand))
    t["pairs_scored"] = int(len(allp))
    if long_:
        t["long_views"] = int(len(lv))
    return {"idx": cidx, "val": val, "S_cand": S_cand.astype(np.float32), "timing": t}


def run(dataset: Path, out: Path, edgenet_path: Path, calib_path: Path, k: int, sample: int,
        workers: int = 4) -> dict:
    t0 = time.time()
    dev = device()
    man = load_manifest(dataset)
    flips = allows_flips(man)
    # edge bands only, extracted in the workers: holding every Piece (and with flips a
    # rotated copy of each) took about 5.6 MB per strip, 59 GB for 10,664 strips
    bands = length_groups(load_dataset(dataset, man, workers=workers, then=piece_bands), flips)
    n = len(man["pieces"])
    views_flipped = np.tile([False, True], n) if flips else np.zeros(n, bool)
    t_load = time.time() - t0
    res = compute(bands, load_edgenet(edgenet_path, dev), load_calibration(calib_path), flips, k, sample, dev)
    del bands
    out.parent.mkdir(parents=True, exist_ok=True)
    info = {"n_pieces": n, "nodes": len(views_flipped), "k": k, "load_seconds": round(t_load, 1),
            **{f"{a}_seconds" if isinstance(v, float) else a: (round(v, 1) if isinstance(v, float) else v)
               for a, v in res.pop("timing").items()},
            "models": {"edgenet": record(edgenet_path),
                       **({"edge_calibration": record(calib_path)} if str(calib_path) != "none" else {})}}
    np.savez(out, ids=np.array([e["id"] for e in man["pieces"]]), views_flipped=views_flipped,
             flips=np.array(flips), info=np.array(json.dumps(info)), **res)
    print(json.dumps(info), flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--edgenet", type=Path, default=Path("models/deep/edgenet_s0.pt"))
    ap.add_argument("--calibration", type=Path, default=Path("models/deep/calibration_s0.json"))
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--sample", type=int, default=48)
    a = ap.parse_args()
    run(a.dataset, a.out, a.edgenet, a.calibration, a.k, a.sample)


if __name__ == "__main__":
    main()

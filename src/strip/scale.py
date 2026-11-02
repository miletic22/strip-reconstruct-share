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


@torch.no_grad()
def embed_half(net, top: np.ndarray, bot: np.ndarray, width: np.ndarray, dev, pad: int, batch: int = 48):
    """train.embed_full, stored in float16 into preallocated tensors (no concatenation
    copies; ~2.5 GB per side for 21,000 views instead of 4.6 GB, doubled while joining).
    The top embeddings come back already padded by `pad` positions at both ends, the
    layout pair_scores needs; et = et_pad[:, pad:-pad]."""
    net.eval()
    n, r, w = top.shape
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
            eb = torch.zeros((n, P, a.shape[2]), dtype=torch.float16, device=dev)
            et_pad = torch.zeros((n, P + 2 * pad, a.shape[2]), dtype=torch.float16, device=dev)
        et_pad[i:i + len(a), pad:pad + P] = (a * live).half()
        eb[i:i + len(a)] = (c * live).half()
    return et_pad, eb


@torch.no_grad()
def shortlist(eb: torch.Tensor, et: torch.Tensor, k: int, max_shift_px: int = 160,
              block: int = 1024, flips: bool = False) -> np.ndarray:
    """(m, k) best successors of each node by a coarse shifted inner product of pooled
    embeddings; never the node itself nor (with flips) its own other view."""
    pool = EMB_POOL // STRIDE
    a = torch.cat([F.avg_pool1d(x.float().transpose(1, 2), pool, pool).transpose(1, 2).half()
                   for x in eb.split(2048)])                                    # (m, Q, D)
    b = torch.cat([F.avg_pool1d(x.float().transpose(1, 2), pool, pool).transpose(1, 2).half()
                   for x in et.split(2048)])
    m, q, d = a.shape
    k = min(k, m - (2 if flips else 1))         # a small pile has fewer candidates than k
    ms = max_shift_px // EMB_POOL
    bp = F.pad(b, (0, 0, ms, ms))
    af = a.reshape(m, q * d)
    out = np.empty((m, k), np.int64)
    rows = torch.arange(m, device=eb.device)
    outer = 4 * block
    for o in range(0, m, outer):
        # the running best over shifts for `outer` rows only, (outer, m) float16, not (m, m);
        # one shifted copy of the tops at a time (all 2 * ms + 1 at once is ~12 GB at 21k views)
        best = torch.full((min(outer, m - o), m), -torch.inf, device=eb.device, dtype=torch.float16)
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
    m, p, d = eb.shape
    nseg = (p + seg - 1) // seg
    ns = 2 * max_shift + 1
    W = p + 2 * max_shift
    out = np.empty(len(I), np.float64)
    for s0 in range(0, len(I), batch):
        ii = torch.as_tensor(I[s0:s0 + batch], device=eb.device)
        jj = torch.as_tensor(J[s0:s0 + batch], device=eb.device)
        a, b = eb[ii].float(), et_pad[jj].float()                        # (B, P, D), (B, P + 2m, D)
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


def compute(bands, edgenet, cal: dict, flips: bool, k: int = 48, sample: int = 48, dev=None,
            seed: int = 0) -> dict:
    """bands: (top, bot, width) of every node (deep.bands.stack_bands; flip_views with flips)."""
    dev = dev or device()
    t = {}
    t0 = time.time()
    top, bot, width = bands
    et_pad, eb = embed_half(edgenet, top, bot, width, dev, pad=40)
    et = et_pad[:, 40:-40]
    m = len(top)
    k = min(k, m - (2 if flips else 1))
    t["embed"] = time.time() - t0
    t0 = time.time()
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
    return {"idx": cidx, "val": val, "S_cand": S_cand.astype(np.float32), "timing": t}


def run(dataset: Path, out: Path, edgenet_path: Path, calib_path: Path, k: int, sample: int,
        workers: int = 4) -> dict:
    t0 = time.time()
    dev = device()
    man = load_manifest(dataset)
    flips = allows_flips(man)
    # edge bands only, extracted in the workers: holding every Piece (and with flips a
    # rotated copy of each) took about 5.6 MB per strip, 59 GB for 10,664 strips
    bands = stack_bands(load_dataset(dataset, man, workers=workers, then=piece_bands))
    n = len(bands[0])
    if flips:
        bands = flip_views(*bands)
    views_flipped = np.tile([False, True], n) if flips else np.zeros(n, bool)
    t_load = time.time() - t0
    res = compute(bands, load_edgenet(edgenet_path, dev), load_calibration(calib_path), flips, k, sample, dev)
    del bands
    out.parent.mkdir(parents=True, exist_ok=True)
    info = {"n_pieces": n, "nodes": len(views_flipped), "k": k, "load_seconds": round(t_load, 1),
            **{f"{a}_seconds" if a != "pairs_scored" else a: (round(v, 1) if isinstance(v, float) else v)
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

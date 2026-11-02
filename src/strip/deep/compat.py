"""Calibrated compatibility matrix for a dataset of strip-shredded pieces.

    python -m strip.deep.compat <dataset_dir> <out.npz> [--edgenet models/deep/edgenet_s0.pt]
           [--pairnet models/deep/pairnet.pt] [--calibration <file> | none] [--topk 12]

Writes (np.savez, no pickles):
  ids        (n,) piece ids, manifest order
  L          (m, m) calibrated log-odds that node j directly follows node i, i.e.
             j's top edge meets i's bottom edge as the pieces lie (diagonal
             -1e4). Nodes are the pieces (m = n) or, when the manifest says
             flips are possible, the 2n views of features.make_views (node
             2k = piece k as scanned, 2k + 1 = turned 180°), and a join and its
             mirror (rot j above rot i) get the same value.
  llr        (m, m) the same without the prior: L = llr + logit(1 / (m - 1)) for
             EdgeNet-only pairs (calibrated on held-out synthetic pages)
  S_edge     (m, m) raw EdgeNet score (max over shifts of the summed per-position
             similarities), shift (m, m) the best shift of j against i in px
  S_pair     (m, m) PairNet logit where it was computed (top-k candidates), nan elsewhere
  emb_top, emb_bottom  (m, P, D) float16 per-position edge embeddings pooled to
             EMB_POOL px; flattened, <emb_bottom[i], emb_top[j]> approximates the
             zero-shift EdgeNet score, so they can go into an inner-product FAISS
             index for candidate search
  views_flipped (m,) bool, flips (scalar bool), model (str)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..contract import load_manifest
from ..features import make_views
from ..pieces import load_dataset
from .bands import piece_bands, stack_bands
from .model import STRIDE, aligned_scores
from .train import device, embed_full, load_edgenet, load_pairnet, to_dev

EMB_POOL = 16
MODELS = Path("models/deep")


def calib_features(S: np.ndarray, flips: bool = False) -> np.ndarray:
    """(m, m, 4) features of every ordered pair for calibration: the raw score, its
    margin over the best other successor of i, its margin over the best other
    predecessor of j, and its z-score within row i. The margins carry what a
    single score cannot: whether j stands out among i's options."""
    S = np.array(S, np.float32)
    m = len(S)
    np.fill_diagonal(S, -np.inf)
    if flips:
        k = np.arange(m)
        S[k, k ^ 1] = -np.inf
    ar = np.arange(m)

    def other_best(A):
        top = np.argpartition(-A, 1, axis=1)[:, :2]
        v = A[ar[:, None], top]
        o = np.argsort(-v, axis=1)
        first, second = top[ar, o[:, 0]], v[ar, o[:, 1]]
        best = v[ar, o[:, 0]]
        return np.where(ar[None, :] == first[:, None], second[:, None], best[:, None])

    row_o = other_best(S)
    col_o = other_best(S.T).T
    fin = np.isfinite(S)
    Sz = np.where(fin, S, np.nan)
    mu, sd = np.nanmean(Sz, axis=1, keepdims=True), np.nanstd(Sz, axis=1, keepdims=True) + 1e-6
    F = np.stack([S, S - row_o, S - col_o, (S - mu) / sd], axis=-1)
    return np.where(np.isfinite(F), F, 0).astype(np.float32)


def edge_llr(S: np.ndarray, cal: dict, flips: bool = False) -> np.ndarray:
    """Calibrated log-likelihood ratio (prior removed) from raw EdgeNet scores."""
    if "w" in cal:
        F = (calib_features(S, flips) - np.array(cal["mu"], np.float32)) / np.array(cal["sd"], np.float32)
        return F @ np.array(cal["w"], np.float32) + cal["b"] - logit(cal["pi"])
    return cal["a"] * S + cal["b"] - logit(cal["pi"])


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def symmetrize_views(M: np.ndarray) -> np.ndarray:
    """(u, v) and (v^1, u^1) are the same contact: average them."""
    o = np.arange(len(M)) ^ 1
    return (M + M[np.ix_(o, o)].T) / 2


@torch.no_grad()
def pair_logits(pairnet, top: np.ndarray, bot: np.ndarray, width: np.ndarray, pairs: np.ndarray,
                shift_px: np.ndarray, dev, batch: int = 24) -> np.ndarray:
    """PairNet logit for each (i, j) in `pairs`, j's top shifted by shift_px along the strip."""
    out = np.zeros(len(pairs), np.float32)
    r, w = top.shape[1:]
    for s in range(0, len(pairs), batch):
        pr, sh = pairs[s:s + batch], shift_px[s:s + batch]
        b = to_dev(bot[pr[:, 0]], dev)
        t = to_dev(top[pr[:, 1]], dev)
        t = F.pad(t, (192, 192))
        idx = (192 + torch.as_tensor(sh, device=dev)[:, None]) + torch.arange(w, device=dev)[None, :]
        t = torch.gather(t, 2, idx.clamp(0, t.shape[2] - 1)[:, None, :].expand(len(pr), r, w))
        live = (torch.arange(w, device=dev)[None, :] < torch.as_tensor(width[pr[:, 0]], device=dev)[:, None])
        b = b * live[:, None]
        lg, _ = pairnet(b, t)
        out[s:s + batch] = lg.float().cpu().numpy()
    return out


def candidates(S: np.ndarray, k: int) -> np.ndarray:
    """(i, j) pairs in the top k of row i or the top k of column j."""
    m = len(S)
    k = min(k, m - 1)
    rows = np.argpartition(-S, k, axis=1)[:, :k]
    cols = np.argpartition(-S, k, axis=0)[:k, :]
    pairs = {(i, int(j)) for i in range(m) for j in rows[i]}
    pairs |= {(int(i), j) for j in range(m) for i in cols[:, j]}
    pairs = np.array(sorted(p for p in pairs if p[0] != p[1]), np.int64)
    return pairs


def view_bands(views) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return stack_bands([piece_bands(v) for v in views])


def reverse_bands(band: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Each strip's band read from its other end (the strip turned 180°)."""
    out = np.zeros_like(band)
    for i, w in enumerate(width):
        out[i, :, :w] = band[i, :, :w][:, ::-1]
    return out


def edge_scores(edgenet, top, bot, width, max_shift: int, tta: bool, dev):
    """Raw EdgeNet scores S[i, j] (j directly below i) and the best rigid shift.

    tta: mirror test-time ensemble. The same contact seen with both strips turned
    180° (rot j above rot i) is scored by the network a second time, with the
    roles of the top and bottom networks swapped, and the two scores averaged.
    Chosen on D3 (development set) only."""
    et, eb = embed_full(edgenet, top, bot, width, dev)
    # row chunk of the score tensor; smaller for big piles (same result, less GPU memory)
    chunk = 64 if len(top) <= 7000 else max(8, int(64 * 7000 ** 2 / len(top) ** 2))
    S, arg = aligned_scores(eb, et, max_shift // STRIDE, chunk=chunk)
    S, shift = S.cpu().numpy().astype(np.float64), arg.cpu().numpy().astype(np.int32) * STRIDE
    if tta:
        et_r, eb_r = embed_full(edgenet, reverse_bands(bot, width), reverse_bands(top, width), width, dev)
        Sm, _ = aligned_scores(eb_r, et_r, max_shift // STRIDE, chunk=chunk)
        S = (S + Sm.cpu().numpy().astype(np.float64).T) / 2
        del et_r, eb_r
    return S, shift, et, eb


def compute(views, edgenet, pairnet=None, calib: dict | None = None, flips: bool = False,
            topk: int = 12, max_shift: int = 160, dev=None, tta: bool = True,
            long_range: float | None = None) -> dict:
    dev = dev or device()
    top, bot, width = view_bands(views)
    S, shift, et, eb = edge_scores(edgenet, top, bot, width, max_shift, tta and not flips, dev)
    m = len(S)
    lr_info = None
    if long_range:
        # pieces shorter than long_range x page length: search the offset along the
        # whole partner (longrange.py); pairs of full strips are unchanged
        from .longrange import long_range as _lr
        S, shift, lr_info = _lr(S, shift, eb, et, width, short_frac=long_range)
        print("long range", lr_info, flush=True)
    if flips:
        S = symmetrize_views(S)
    np.fill_diagonal(S, -np.inf)
    calib = calib or {}
    ca = calib.get("edge", {"a": 1.0, "b": 0.0, "pi": 0.5})
    prior = logit(1.0 / max(m - 1, 2))
    llr = edge_llr(S, ca, flips).astype(np.float64)
    L = llr + prior
    S_pair = np.full_like(S, np.nan)
    if pairnet is not None:
        pairs = candidates(S, topk)
        z = pair_logits(pairnet, top, bot, width, pairs, shift[pairs[:, 0], pairs[:, 1]], dev)
        S_pair[pairs[:, 0], pairs[:, 1]] = z
        if flips:  # average with the mirrored contact where both were scored
            o = np.arange(m) ^ 1
            mir = S_pair[np.ix_(o, o)].T
            S_pair = np.where(np.isnan(mir), S_pair, np.where(np.isnan(S_pair), mir, (S_pair + mir) / 2))
        cb = calib.get("pair")
        if cb:
            sel = ~np.isnan(S_pair)
            # posterior among top-k candidates, fitted on held-out synthetic sets of
            # similar size; the candidate base rate barely depends on m at fixed k
            comb = cb["w"][0] * S[sel] + cb["w"][1] * S_pair[sel] + cb["b"]
            L[sel] = comb
            llr[sel] = comb - prior
    np.fill_diagonal(L, -1e4)
    np.fill_diagonal(llr, -1e4)
    pool = EMB_POOL // STRIDE
    et_p = F.avg_pool1d(et.transpose(1, 2), pool, pool).transpose(1, 2) * pool
    eb_p = F.avg_pool1d(eb.transpose(1, 2), pool, pool).transpose(1, 2)
    S_fin = np.where(np.isfinite(S), S, -1e9)
    extra = {} if lr_info is None else {"long_range": np.array(json.dumps(lr_info))}
    return {**extra, "L": L.astype(np.float32), "llr": llr.astype(np.float32), "S_edge": S_fin.astype(np.float32),
            "shift": shift, "S_pair": S_pair.astype(np.float32),
            "emb_top": et_p.cpu().numpy().astype(np.float16), "emb_bottom": eb_p.cpu().numpy().astype(np.float16)}


def load_calibration(path: Path | str) -> dict:
    """A calibration file; "none" for raw, uncalibrated scores. A missing file is an error."""
    if str(path) == "none":
        return {}
    if not Path(path).exists():
        raise FileNotFoundError(f"calibration {path} not found (pass --calibration none for raw scores)")
    return json.loads(Path(path).read_text())


def run(dataset: Path, out: Path, edgenet_path: Path, pairnet_path: Path | None, calib_path: Path | None,
        topk: int, workers: int = 8, tta: bool = True, long_range: float | None = None) -> dict:
    t0 = time.time()
    dev = device()
    man = load_manifest(dataset)
    flips = bool(man["scenario"].get("flips_possible", False))
    pieces = load_dataset(dataset, man, workers=workers)
    views = make_views(pieces) if flips else pieces
    edgenet = load_edgenet(edgenet_path, dev)
    pairnet = load_pairnet(pairnet_path, dev) if pairnet_path else None
    if calib_path is None:                      # the ensemble runs only without flips (edge_scores)
        calib_path = MODELS / ("calibration_s0tta.json" if tta and not flips else "calibration_s0.json")
    calib = load_calibration(calib_path)
    if pairnet is None:
        calib.pop("pair", None)
    t1 = time.time()
    res = compute(views, edgenet, pairnet, calib, flips, topk, dev=dev, tta=tta, long_range=long_range)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = "edgenet" + ("+pairnet" if pairnet is not None else "")
    np.savez(out, ids=np.array([p.id for p in pieces]), views_flipped=np.array([v.flipped for v in views]),
             flips=np.array(flips), model=np.array(model), **res)
    info = {"n_pieces": len(pieces), "nodes": len(views), "model": model,
            "extract_seconds": round(t1 - t0, 1), "score_seconds": round(time.time() - t1, 1)}
    print(json.dumps(info), flush=True)
    return info


def recalibrate(src: Path, out: Path, calib_path: Path) -> None:
    """Re-derive L and llr from a compat file's stored raw scores with a new
    calibration (EdgeNet-only files)."""
    z = dict(np.load(src))
    cal = load_calibration(calib_path)["edge"]
    S = z["S_edge"].astype(np.float64)
    m = len(S)
    flips = bool(z["flips"])
    llr = edge_llr(S, cal, flips).astype(np.float64)
    L = llr + logit(1.0 / max(m - 1, 2))
    np.fill_diagonal(L, -1e4)
    np.fill_diagonal(llr, -1e4)
    z["L"], z["llr"] = L.astype(np.float32), llr.astype(np.float32)
    np.savez(out, **z)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--edgenet", type=Path, default=MODELS / "edgenet_s0.pt")
    ap.add_argument("--pairnet", type=Path, default=None)
    ap.add_argument("--calibration", type=Path, default=None,
                    help="calibration of the EdgeNet scores; 'none' for raw scores (default: "
                         "calibration_s0tta.json when the mirror ensemble runs, else calibration_s0.json)")
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-tta", action="store_true", help="skip the mirror test-time ensemble")
    ap.add_argument("--long-range", type=float, default=None, metavar="FRAC",
                    help="pieces shorter than FRAC x page length get a whole-length offset search (longrange.py)")
    ap.add_argument("--recalibrate", type=Path, metavar="NPZ",
                    help="only recompute L from this compat file's S_edge with --calibration")
    a = ap.parse_args()
    if a.recalibrate:
        if a.calibration is None:
            ap.error("--recalibrate needs --calibration")
        recalibrate(a.recalibrate, a.out, a.calibration)
        return
    run(a.dataset, a.out, a.edgenet, a.pairnet, a.calibration, a.topk, a.workers, tta=not a.no_tta,
        long_range=a.long_range)


if __name__ == "__main__":
    main()

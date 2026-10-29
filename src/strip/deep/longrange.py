"""Long-range alignment for short pieces (torn fragments, folded strips).

EdgeNet scores a pair at the best shift within +-max_shift (160 px) along the
strip (model.aligned_scores). That covers torn-off ends and stretch, but a torn
fragment or a strip shortened by a fold-over can sit anywhere along its
partner's length, thousands of px away from where its own band starts. For
pairs in which at least one piece is much shorter than a page:

  1. search  the vertical offset over the whole overlap range with pooled
             embeddings (EMB_POOL px per position): one FFT cross-correlation
             per (short piece, any piece) pair, as batched real matmuls over
             frequencies; offsets whose overlap is under `min_overlap_px` are
             not considered;
  2. refine  the `topk` best partners of every short piece (as bottom: its row,
             as top: its column), at their best coarse offsets, with the exact
             score of aligned_scores (same segments and slack), searched
             +-one pooled step around the coarse offset;
  3. keep    S[i, j] = max(aligned score, refined long-range score).

Only pairs touching a short piece change, so clean full strips are scored
exactly as before.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import STRIDE


def _pool(e: torch.Tensor, k: int) -> torch.Tensor:
    """(m, P, D) -> (m, ceil(P / k), D), sum over each window."""
    m, p, d = e.shape
    q = (p + k - 1) // k
    e = F.pad(e, (0, 0, 0, q * k - p))
    return e.reshape(m, q, k, d).sum(2)


@torch.no_grad()
def coarse_xcorr(A: torch.Tensor, B: torch.Tensor, nfft: int, chunk: int = 24):
    """For every a in A (bottom, (na, Q, D)) and b in B (top, (nb, Q, D)):
    C[a, b, s] = sum_q <A[a, q], B[b, q + s]>, s in [-(Q - 1), Q - 1].
    Yields (start index, (c, nb, 2Q - 1) correlations) per chunk of A."""
    na, q, d = A.shape
    fb = torch.fft.rfft(B.permute(0, 2, 1), n=nfft, dim=-1)          # (nb, D, F)
    br = fb.real.permute(2, 1, 0).contiguous()                         # (F, D, nb)
    bi = fb.imag.permute(2, 1, 0).contiguous()
    for s0 in range(0, na, chunk):
        fa = torch.fft.rfft(A[s0:s0 + chunk].permute(0, 2, 1), n=nfft, dim=-1)   # (c, D, F)
        ar = fa.real.permute(2, 0, 1).contiguous()                     # (F, c, D)
        ai = fa.imag.permute(2, 0, 1).contiguous()
        cr = torch.bmm(ar, br) + torch.bmm(ai, bi)                     # conj(a) * b, (F, c, nb)
        ci = torch.bmm(ar, bi) - torch.bmm(ai, br)
        c = torch.complex(cr, ci).permute(1, 2, 0)                     # (c, nb, F)
        x = torch.fft.irfft(c, n=nfft, dim=-1)                         # circular, lag s at index s mod nfft
        x = torch.cat([x[..., nfft - (q - 1):], x[..., :q]], -1)       # lags -(Q-1) .. Q-1
        yield s0, x


@torch.no_grad()
def exact_pairs(eb: torch.Tensor, et: torch.Tensor, ii: torch.Tensor, jj: torch.Tensor, s0: torch.Tensor,
                radius: int, seg: int = 128, slack: int = 4, batch: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """aligned_scores for given pairs, with the global shift searched only within
    s0 +- radius positions (s0 per pair). Returns (score, best global shift)."""
    m, p, d = eb.shape
    nseg = (p + seg - 1) // seg
    lo, hi = -(radius + slack), radius + slack
    nd = hi - lo + 1
    out_s = torch.empty(len(ii), device=eb.device)
    out_k = torch.empty(len(ii), dtype=torch.long, device=eb.device)
    pos = torch.arange(p, device=eb.device)
    segid = (pos // seg)
    for b0 in range(0, len(ii), batch):
        i, j, s = ii[b0:b0 + batch], jj[b0:b0 + batch], s0[b0:b0 + batch]
        a = eb[i]                                                       # (B, P, D)
        dots = []
        for k, dd in enumerate(range(lo, hi + 1)):
            idx = pos[None, :] + (s + dd)[:, None]                      # et[j, p + s + dd]
            ok = ((idx >= 0) & (idx < p)).float()
            t = et[j[:, None], idx.clamp(0, p - 1)]                     # (B, P, D)
            dots.append((a * t).sum(-1) * ok)                           # (B, P)
        dots = torch.stack(dots, 1)                                     # (B, nd, P)
        segsum = torch.zeros(len(i), nd, nseg, device=eb.device).index_add_(2, segid, dots)
        loc = F.max_pool1d(segsum.permute(0, 2, 1).reshape(-1, 1, nd), 2 * slack + 1, 1, slack)
        loc = loc.reshape(len(i), nseg, nd).sum(1)                      # (B, nd): per global shift
        loc = loc[:, slack:nd - slack]                                  # global shifts s - radius .. s + radius
        best, arg = loc.max(1)
        out_s[b0:b0 + batch] = best
        out_k[b0:b0 + batch] = s + arg - radius
    return out_s, out_k


@torch.no_grad()
def long_range(S: np.ndarray, shift: np.ndarray, eb: torch.Tensor, et: torch.Tensor, width: np.ndarray,
               short_frac: float = 0.8, pool: int = 4, topk: int = 16, min_overlap_px: int = 400,
               page_len: float | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """S, shift: aligned scores (m, m) and best shifts in px; eb, et: (m, P, D)
    full-resolution embeddings (zero past each strip's end); width: strip lengths
    in px. A piece is short if its length is under short_frac x the page length
    (default: the 90th percentile of lengths). Returns updated copies of S and
    shift and a small report."""
    dev = eb.device
    m, p, d = eb.shape
    page_len = page_len or float(np.percentile(width, 90))
    short = np.where(width < short_frac * page_len)[0]
    info = {"short": int(len(short)), "page_len": page_len, "changed": 0}
    if not len(short):
        return S, shift, info
    S, shift = S.copy(), shift.copy()
    if dev.type == "mps":
        torch.mps.empty_cache()
    chunk = 24 if m <= 7000 else 8                                      # GPU memory on big piles
    ebq, etq = _pool(eb, pool), _pool(et, pool)                         # (m, Q, D)
    q = ebq.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2 * q)))
    wq = torch.as_tensor(np.ceil(width / (STRIDE * pool)).astype(np.float32), device=dev)
    min_ov = min_overlap_px / (STRIDE * pool)
    lags = torch.arange(-(q - 1), q, device=dev).float()

    def masked(x, la, lb):
        # overlap of a (positions 0..la) with b shifted by s (b's q + s): [max(0, -s), min(la, lb - s))
        ov = torch.minimum(la[:, None, None], lb[None, :, None] - lags) - torch.clamp(-lags, min=0)
        return torch.where(ov >= torch.minimum(torch.as_tensor(min_ov, device=dev),
                                               0.6 * torch.minimum(la[:, None, None], lb[None, :, None])),
                           x, torch.full_like(x, -1e9))

    sel = torch.as_tensor(short, device=dev)
    k = min(topk, m - 1)
    pairs, shifts = [], []
    # short pieces as the upper piece (their bottom edge): rows
    for s0, x in coarse_xcorr(ebq[sel], etq, nfft, chunk):
        rows = sel[s0:s0 + x.shape[0]]
        x = masked(x, wq[rows], wq)
        x[torch.arange(len(rows), device=dev), rows] = -1e9
        best, arg = x.max(-1)                                           # (c, m)
        del x
        top = best.topk(k, 1).indices                                   # (c, k)
        pairs.append(torch.stack([rows[:, None].expand(-1, k), top], -1).reshape(-1, 2))
        shifts.append(lags[arg.gather(1, top)].reshape(-1))
    # short pieces as the lower piece (their top edge): columns, all bottoms vs short tops
    cb = torch.full((m, len(short)), -1e9, device=dev)
    ca = torch.zeros((m, len(short)), device=dev)
    for s0, x in coarse_xcorr(ebq, etq[sel], nfft, chunk):
        rows = torch.arange(s0, s0 + x.shape[0], device=dev)
        x = masked(x, wq[rows], wq[sel])
        x[rows[:, None] == sel[None, :]] = -1e9
        best, arg = x.max(-1)                                           # (c, n_short)
        cb[s0:s0 + x.shape[0]] = best
        ca[s0:s0 + x.shape[0]] = lags[arg]
    top = cb.topk(k, 0).indices                                         # (k, n_short)
    pairs.append(torch.stack([top, sel[None, :].expand(k, -1)], -1).reshape(-1, 2))
    shifts.append(ca.gather(0, top).reshape(-1))
    P_ = torch.cat(pairs)
    shifts = (torch.cat(shifts) * pool).long()
    ii, jj = P_[:, 0], P_[:, 1]
    # dedupe pairs (keep first)
    key = ii * m + jj
    uk, inv = torch.unique(key, return_inverse=True)
    first = torch.full((len(uk),), len(key), dtype=torch.long, device=dev).scatter_reduce(
        0, inv, torch.arange(len(key), device=dev), "amin")
    ii, jj, shifts = ii[first], jj[first], shifts[first]
    sc, sh = exact_pairs(eb, et, ii, jj, shifts, radius=pool + 1)
    sc, sh = sc.cpu().numpy(), sh.cpu().numpy() * STRIDE
    ii, jj = ii.cpu().numpy(), jj.cpu().numpy()
    better = sc > S[ii, jj]
    S[ii[better], jj[better]] = sc[better]
    shift[ii[better], jj[better]] = sh[better]
    info.update(changed=int(better.sum()), candidates=int(len(ii)))
    return S, shift, info

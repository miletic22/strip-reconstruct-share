"""Edge-compatibility networks.

EdgeNet  (variant A, after Paixão et al. CVPR 2020: asymmetric metric learning on
         small edge samples, per-position scores summed along the strip)
    Two small CNNs, one for bottom edges and one for top edges, map an R x W
    edge band to a sequence of embeddings, one every STRIDE px along the strip.
    The score of "j directly below i" is the best, over shifts s of the two
    strips along their length, of sum_p <bottom_i[p], top_j[p + s]>. Each piece
    is embedded once, so all n^2 pairs cost one matrix product per shift.

PairNet  (variant B, two-sided crops through a pretrained timm backbone)
    The bottom band of i (far rows first) stacked on the top band of j (near rows
    first) forms a 2R x W image with the cut in the middle. A pretrained ResNet
    trunk (timm, ImageNet weights) reads it and a head gives a log-likelihood
    ratio per position; their sum is the pair's score. It sees both sides at
    once (strokes crossing the cut, cross-edge context) but costs one forward
    pass per pair, so it re-scores EdgeNet's candidates at EdgeNet's alignment.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 4


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))


class SideNet(nn.Module):
    """R x W band -> (W / STRIDE) x dim embeddings."""

    def __init__(self, rows: int = 24, dim: int = 64, width: int = 32):
        super().__init__()
        self.f = nn.Sequential(_block(1, width), nn.MaxPool2d(2), _block(width, 2 * width), nn.MaxPool2d(2),
                               _block(2 * width, 4 * width))
        h = rows // 4
        self.collapse = nn.Sequential(nn.Conv2d(4 * width, 4 * width, (h, 1), bias=False),
                                      nn.BatchNorm2d(4 * width), nn.ReLU(True))
        self.ctx = nn.Sequential(nn.Conv1d(4 * width, 4 * width, 5, padding=2), nn.ReLU(True),
                                 nn.Conv1d(4 * width, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, R, W) -> (B, P, D)
        x = x[:, None]
        if next(self.parameters()).is_contiguous(memory_format=torch.channels_last) and x.dim() == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        z = self.collapse(self.f(x)).squeeze(2)
        return self.ctx(z).transpose(1, 2)


class EdgeNet(nn.Module):
    def __init__(self, rows: int = 24, dim: int = 64, width: int = 32):
        super().__init__()
        self.top, self.bot = SideNet(rows, dim, width), SideNet(rows, dim, width)
        self.log_scale = nn.Parameter(torch.tensor(-2.0))
        self.cfg = {"rows": rows, "dim": dim, "width": width}

    def embed(self, top: torch.Tensor | None, bot: torch.Tensor | None):
        return (None if top is None else self.top(top)), (None if bot is None else self.bot(bot))


def shifted_scores(eb: torch.Tensor, et: torch.Tensor, max_shift: int, chunk: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """S[a, b] = max_s sum_p <eb[a, p], et[b, p + s]>, |s| <= max_shift positions.

    eb: (Na, P, D) bottom embeddings, et: (Nb, P, D) top embeddings.
    Returns (scores (Na, Nb), argmax shift (Na, Nb) in positions)."""
    na, p, d = eb.shape
    best = torch.full((na, et.shape[0]), -1e9, device=eb.device)
    arg = torch.zeros((na, et.shape[0]), dtype=torch.int16, device=eb.device)
    a2 = eb.reshape(na, p * d)
    for s in range(-max_shift, max_shift + 1):
        sh = torch.zeros_like(et)
        if s >= 0:
            sh[:, :p - s] = et[:, s:]
        else:
            sh[:, -s:] = et[:, :p + s]
        b2 = sh.reshape(et.shape[0], p * d)
        for i in range(0, na, chunk):
            sc = a2[i:i + chunk] @ b2.T
            better = sc > best[i:i + chunk]
            best[i:i + chunk] = torch.where(better, sc, best[i:i + chunk])
            arg[i:i + chunk] = torch.where(better, torch.full_like(arg[i:i + chunk], s), arg[i:i + chunk])
    return best, arg


class PairNet(nn.Module):
    def __init__(self, backbone: str = "resnet18", pretrained: bool = True, rows: int = 24):
        super().__init__()
        import timm
        self.trunk = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                       out_indices=(2,), in_chans=1)
        c = self.trunk.feature_info.channels()[-1]
        self.head = nn.Sequential(nn.Conv1d(2 * c, 128, 3, padding=1), nn.ReLU(True), nn.Conv1d(128, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.bias = nn.Parameter(torch.zeros(()))
        self.cfg = {"backbone": backbone, "rows": rows}

    def forward(self, bot: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        """bot, top: (B, R, W) bands, nearest row first; returns (B,) logits and per-position LLRs."""
        x = torch.cat([bot.flip(1), top], dim=1)[:, None]              # (B, 1, 2R, W), cut in the middle
        x = F.interpolate(x, scale_factor=(2.0, 1.0), mode="bilinear", align_corners=False)
        x = (x - 0.1) / 0.25
        f = self.trunk(x)[-1]                                           # (B, C, h, W / 8)
        f = torch.cat([f.mean(2), f.amax(2)], 1)
        llr = self.head(f).squeeze(1)                                   # (B, W / 8)
        return llr.sum(1) + self.bias, llr


def aligned_scores(eb: torch.Tensor, et: torch.Tensor, max_shift: int = 40, seg: int = 128,
                   slack: int = 4, chunk: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Score with a piecewise alignment along the strip.

    The strip is split into segments of `seg` positions (seg * STRIDE px). One
    global shift s0 (|s0| <= max_shift positions) places j against i, and each
    segment may move a further `slack` positions, so torn-off ends (a global
    offset) and slightly different stretch of the two strips are both absorbed:
        S[a, b] = max_s0 sum_seg max_{|s - s0| <= slack} sum_{p in seg} <eb[a, p], et[b, p + s]>
    Returns (S (Na, Nb), best rigid shift in positions (Na, Nb))."""
    na, p, d = eb.shape
    nb = et.shape[0]
    nseg = (p + seg - 1) // seg
    ns = 2 * max_shift + 1
    padded = F.pad(et, (0, 0, max_shift, max_shift))                      # (Nb, P + 2m, D)
    best = torch.empty((na, nb), device=eb.device)
    arg = torch.empty((na, nb), dtype=torch.int16, device=eb.device)
    for i in range(0, na, chunk):
        a = eb[i:i + chunk]
        sc = torch.empty((a.shape[0], nb, nseg, ns), device=eb.device)
        for k, s in enumerate(range(-max_shift, max_shift + 1)):
            sh = padded[:, max_shift + s:max_shift + s + p]                # et[:, p + s]
            for g in range(nseg):
                lo, hi = g * seg, min(p, (g + 1) * seg)
                sc[:, :, g, k] = a[:, lo:hi].reshape(a.shape[0], -1) @ sh[:, lo:hi].reshape(nb, -1).T
        loc = F.max_pool1d(sc.reshape(-1, 1, ns), 2 * slack + 1, 1, slack).reshape(sc.shape)
        tot = loc.sum(2)                                                    # (chunk, Nb, ns)
        best[i:i + chunk] = tot.max(2).values
        j = sc.sum(2).argmax(2)                                             # exact global shift
        arg[i:i + chunk] = (j - max_shift).to(torch.int16)
    return best, arg

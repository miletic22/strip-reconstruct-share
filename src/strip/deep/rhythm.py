"""Line rhythm across a cut, for pages fed sideways (cuts parallel to the text lines).

When the cut runs between two text lines, neither edge carries ink, so edge matching has
nothing to compare. The rows of ink next to the cut still do: the line above ends a
measurable distance before the cut and the line below starts a measurable distance after
it, and on one page the gap from one line to the next is (nearly) constant. Whether two
strips meet is then a question of whether their row profiles add up to this page's line
rhythm, which no single edge can know, so the score is conditioned on a summary of every
strip on the page.

Input per strip: the edge bands of strip.deep.bands (24 rows next to each cut, ink 0-255)
cut into K windows along the strip, each reduced to two row profiles (mean ink and the
share of inked columns). A text line drifts across a strip with feed skew (about 15 px
over 210 mm at 0.35°), so the windows are scored separately and their logits averaged.

    python -m strip.deep.rhythm train --cache runs/deep/cache/sr_sideways_only \
        --out models/deep/rhythm_s0.pt
    python -m strip.deep.rhythm score <dataset> <out.npz> --model models/deep/rhythm_s0.pt

score writes R (n, n): the rhythm logit that j follows i, for pairs on the same page
(ground-truth pages: the single-page protocol), nan elsewhere.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROWS = 24
K = 8                     # windows along the strip
CTX = 32


def profiles(band: np.ndarray, width: np.ndarray, k: int = K) -> np.ndarray:
    """(n, R, W) uint8 bands -> (n, 2, R, k) float32: mean ink and inked share per row
    in k equal windows along each strip's own length."""
    n, r, _ = band.shape
    out = np.zeros((n, 2, r, k), np.float32)
    for i in range(n):
        w = int(width[i])
        b = band[i, :, :w].astype(np.float32) / 255.0
        edges = np.linspace(0, w, k + 1).astype(int)
        for s in range(k):
            seg = b[:, edges[s]:max(edges[s + 1], edges[s] + 1)]
            out[i, 0, :, s] = seg.mean(1)
            out[i, 1, :, s] = (seg > 0.3).mean(1)
    return out


class RhythmNet(nn.Module):
    def __init__(self, rows: int = ROWS, ch: int = 48, ctx: int = CTX):
        super().__init__()
        self.ctx_enc = nn.Sequential(nn.Conv1d(2, 32, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(32, 32, 5, padding=2), nn.GELU(),
                                     nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(128, ctx))
        self.c1 = nn.Conv1d(2, ch, 5, padding=2)
        self.c2 = nn.Conv1d(ch, ch, 5, padding=2, dilation=1)
        self.c3 = nn.Conv1d(ch, ch, 5, padding=4, dilation=2)
        self.film = nn.Linear(ctx, 6 * ch)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch * 2 * rows, 64), nn.GELU(), nn.Linear(64, 1))

    def context(self, top: torch.Tensor, bot: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """top, bot: (n, 2, R, K) profiles of one page's strips -> (ctx,). Both read
        down the page: a top band from its cut inward, a bottom band inward to its cut.
        mask (n,) marks real strips when the page is padded to a fixed size."""
        win = torch.cat([top.mean(-1), bot.flip(2).mean(-1)], 0)        # (2n, 2, R)
        e = self.ctx_enc(win)
        if mask is None:
            return e.mean(0)
        m = torch.cat([mask, mask]).float()[:, None]
        return (e * m).sum(0) / m.sum()

    def forward(self, bot_a: torch.Tensor, top_b: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """bot_a, top_b: (m, 2, R, K) for m pairs; ctx (ctx,) -> (m,) logits."""
        m = bot_a.shape[0]
        x = torch.cat([bot_a.flip(2), top_b], 2)                         # (m, 2, 2R, K): down the page
        x = x.permute(0, 3, 1, 2).reshape(m * K, 2, -1)
        g = self.film(ctx).view(6, -1, 1)
        h = F.gelu(self.c1(x) * (1 + g[0]) + g[1])
        h = F.gelu(self.c2(h) * (1 + g[2]) + g[3]) + h
        h = F.gelu(self.c3(h) * (1 + g[4]) + g[5]) + h
        return self.head(h).view(m, K).mean(1)

    def page_matrix(self, top: torch.Tensor, bot: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        n = top.shape[0]
        ctx = self.context(top, bot)
        ii, jj = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        ii, jj = ii.reshape(-1), jj.reshape(-1)
        out = []
        for s in range(0, len(ii), chunk):
            out.append(self(bot[ii[s:s + chunk]], top[jj[s:s + chunk]], ctx))
        return torch.cat(out).view(n, n)


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_pages(caches: list[Path], split: str, val_frac: float = 0.12) -> list[dict]:
    pages = []
    for cache in caches:
        for e in json.loads((cache / "index.json").read_text()):
            h = int(hashlib.sha1(e["doc"].encode()).hexdigest(), 16) % 1000 / 1000
            if (h < val_frac) != (split == "val"):
                continue
            d = np.load(cache / e["file"])
            k = d["k"]
            if (np.diff(k) == 1).sum() < 2:
                continue
            pages.append({"top": profiles(d["top"], d["width"]), "bot": profiles(d["bot"], d["width"]), "k": k})
    return pages


BLOCK, CTX_PAD = 48, 128     # fixed shapes: the GPU recompiles for every new page size


def _pad(x: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n,) + x.shape[1:], x.dtype)
    out[:len(x)] = x[:n]
    return out


def page_loss(net: RhythmNet, pg: dict, dev, rng: np.random.Generator | None = None) -> tuple[torch.Tensor, int, int]:
    """Successor and predecessor cross-entropy over one block of up to BLOCK consecutive
    strips of a page (all of them when rng is None and the page is small enough);
    the context always comes from the whole page."""
    k, n = pg["k"], len(pg["k"])
    s0 = 0 if rng is None or n <= BLOCK else int(rng.integers(n - BLOCK + 1))
    sel = np.arange(s0, min(n, s0 + BLOCK))
    cmask = torch.from_numpy(_pad(np.ones(n, bool), CTX_PAD)).to(dev)
    ctx = net.context(torch.from_numpy(_pad(pg["top"], CTX_PAD)).to(dev),
                      torch.from_numpy(_pad(pg["bot"], CTX_PAD)).to(dev), cmask)
    top = torch.from_numpy(_pad(pg["top"][sel], BLOCK)).to(dev)
    bot = torch.from_numpy(_pad(pg["bot"][sel], BLOCK)).to(dev)
    ii, jj = torch.meshgrid(torch.arange(BLOCK), torch.arange(BLOCK), indexing="ij")
    S = net(bot[ii.reshape(-1)], top[jj.reshape(-1)], ctx).view(BLOCK, BLOCK)
    m = len(sel)
    bad = torch.ones(BLOCK, BLOCK, dtype=torch.bool, device=dev)
    bad[:m, :m] = False
    bad |= torch.eye(BLOCK, dtype=torch.bool, device=dev)
    S = S.masked_fill(bad, -1e4)
    rows = np.where(np.diff(k[sel]) == 1)[0]
    if len(rows) == 0:
        return S.sum() * 0, 0, 0
    r = torch.from_numpy(rows).to(dev)
    loss = F.cross_entropy(S[r], r + 1) + F.cross_entropy(S[:, r + 1].T, r)
    hit = int((S[r].argmax(1) == r + 1).sum())
    return loss, hit, len(rows)


def train(args) -> None:
    dev = device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tr, va = load_pages(args.cache, "train"), load_pages(args.cache, "val")
    print(f"train pages {len(tr)}, val pages {len(va)}", flush=True)
    net = RhythmNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    t0, best = time.time(), -1.0
    for step in range(1, args.steps + 1):
        net.train()
        loss = sum(page_loss(net, tr[i], dev, rng)[0] for i in rng.integers(len(tr), size=args.batch)) / args.batch
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            net.eval()
            with torch.no_grad():
                h = n = 0
                for pg in va:
                    _, a, b = page_loss(net, pg, dev)
                    h, n = h + a, n + b
            print(f"  val same-page top1 {h / n:.4f} (n={n})", flush=True)
            if h / n > best:
                best = h / n
                torch.save({"state": net.state_dict(), "meta": {"step": step, "val_top1": best, "args": {
                    k: str(v) for k, v in vars(args).items()}}}, args.out)
    print(f"trained in {time.time() - t0:.0f}s, best val top1 {best:.4f}", flush=True)


def score(args) -> None:
    from ..contract import GroundTruth, load_manifest
    from ..pieces import load_dataset
    from .compat import view_bands
    dev = device()
    net = RhythmNet().to(dev)
    net.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=False)["state"])
    net.eval()
    man = load_manifest(args.dataset)
    pieces = load_dataset(args.dataset, man, workers=args.workers)
    top, bot, width = view_bands(pieces)
    P_top, P_bot = profiles(top, width), profiles(bot, width)
    ids = [p.id for p in pieces]
    pos = {p: i for i, p in enumerate(ids)}
    gt = GroundTruth.load(args.dataset / "ground_truth.json")
    R = np.full((len(ids), len(ids)), np.nan, np.float32)
    with torch.no_grad():
        for pg in gt.pages.values():
            idx = np.array([pos[s] for s in pg.strip_ids if s is not None and s in pos])
            if len(idx) < 2:
                continue
            S = net.page_matrix(torch.from_numpy(P_top[idx]).to(dev), torch.from_numpy(P_bot[idx]).to(dev))
            R[np.ix_(idx, idx)] = S.cpu().numpy()
    # ink right at each cut (rows 0-3, mean over the strip): how much an edge model can see
    np.savez(args.out, ids=np.array(ids), R=R, edge_ink_top=P_top[:, 0, :4].mean((1, 2)),
             edge_ink_bot=P_bot[:, 0, :4].mean((1, 2)))
    print(f"rhythm scores for {len(ids)} strips -> {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache", type=Path, nargs="+", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--eval-every", type=int, default=500)
    t.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("dataset", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else score(a)


if __name__ == "__main__":
    main()

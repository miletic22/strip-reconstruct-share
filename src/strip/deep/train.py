"""Self-supervised training on virtually shredded pages (no manual labels).

Positives: bottom edge of strip k with top edge of strip k + 1 of the same
shredded page (in piece coordinates: right edge of the original strip k with
the left edge of strip k + 1). Negatives: every other pairing in the batch,
which includes the other strips of the same page cut at the same place along
the strip (hard: same text lines, same layout) and strips of other pages.

    python -m strip.deep.train a --cache runs/deep/cache/sr_v1 --out models/deep/edgenet.pt
    python -m strip.deep.train b --cache runs/deep/cache/sr_v1 --edgenet models/deep/edgenet.pt \
        --out models/deep/pairnet.pt

Pages of a few source documents (--val-frac, chosen by document) are held out
for validation and calibration; the benchmarks D1-D3 are never read here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import STRIDE, EdgeNet, PairNet, aligned_scores, shifted_scores
from ..weights import torch_load


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ------------------------------------------------------------------ data

class PageStore:
    """All cached shredded pages in memory; split train / val by source document."""

    def __init__(self, caches: list[Path], val_frac: float = 0.12, split: str = "train",
                 max_pages: int | None = None):
        self.pages = []
        for cache in caches:
            index = json.loads((Path(cache) / "index.json").read_text())
            for e in index:
                if max_pages and len(self.pages) >= max_pages:
                    break
                h = int(hashlib.sha1(e["doc"].encode()).hexdigest(), 16) % 1000 / 1000
                if (h < val_frac) != (split == "val"):
                    continue
                d = np.load(Path(cache) / e["file"])
                pg = {k: d[k] for k in ("top", "bot", "width", "k", "ink")}
                pg["pairs"] = np.where(np.diff(pg["k"]) == 1)[0]
                pg["off"] = pair_offsets(pg)
                pg["doc"] = e["doc"]
                if len(pg["pairs"]) >= 2:
                    prof = pg["top"].astype(np.float32).sum((0, 1)) + pg["bot"].astype(np.float32).sum((0, 1))
                    pg["cum"] = np.concatenate([[0], np.cumsum(prof)])
                    self.pages.append(pg)
        self.docs = sorted({p["doc"] for p in self.pages})

    def __len__(self) -> int:
        return len(self.pages)


def pair_offsets(pg: dict, rows: int = 6, rng_px: int = 160) -> np.ndarray:
    """Rough alignment of strip k + 1 against strip k along their length (px), from
    the ink profiles next to the shared cut (torn-off ends and stretch shift whole
    strips). 0 where the correlation is weak; the model still searches a range."""
    off = np.zeros(len(pg["k"]), np.int32)
    for i in pg["pairs"]:
        a = pg["bot"][i, :rows].astype(np.float32).mean(0)
        b = pg["top"][i + 1, :rows].astype(np.float32).mean(0)
        a, b = a - a.mean(), b - b.mean()
        n = 1 << int(np.ceil(np.log2(len(a) + rng_px + 1)))
        c = np.fft.irfft(np.conj(np.fft.rfft(a, n)) * np.fft.rfft(b, n), n)
        c = np.concatenate([c[-rng_px:], c[:rng_px + 1]])                # shifts -rng..rng
        norm = np.linalg.norm(a) * np.linalg.norm(b) + 1e-6
        j = int(np.argmax(c))
        if c[j] / norm > 0.3:
            off[i] = j - rng_px
    return off


def _crop(band: np.ndarray, x0: int, length: int) -> np.ndarray:
    r, w = band.shape
    out = np.zeros((r, length), np.uint8)
    a, b = max(0, x0), min(w, x0 + length)
    if b > a:
        out[:, a - x0:b - x0] = band[:, a:b]
    return out


def sample_batch(store: PageStore, rng: np.random.Generator, groups: int, per: int, length: int,
                 max_jitter: int, top_margin: int = 0):
    """Positive pairs, `per` from each of `groups` pages, all pairs of a page cut at
    the same place along the strip. Returns bottoms (N, R, L), tops (N, R, L + 2 *
    top_margin), group ids."""
    bots, tops, gid, jit = [], [], [], []
    for g in range(groups):
        pg = store.pages[rng.integers(len(store))]
        pairs = rng.permutation(pg["pairs"])[:per]
        wmin = int(pg["width"][np.concatenate([pairs, pairs + 1])].min())
        hi = max(1, wmin - length)
        # place the window where there is ink (but sometimes anywhere)
        if rng.random() < 0.85:
            cum = pg["cum"]
            starts = np.arange(hi)
            win = cum[np.minimum(starts + length, len(cum) - 1)] - cum[starts]
            p = win + 1e-3 * win.max() + 1e-6
            x0 = int(rng.choice(starts, p=p / p.sum()))
        else:
            x0 = int(rng.integers(hi))
        for i in pairs:
            d = int(rng.integers(-max_jitter, max_jitter + 1))
            bots.append(_crop(pg["bot"][i], x0, length))
            tops.append(_crop(pg["top"][i + 1], x0 + pg["off"][i] + d - top_margin, length + 2 * top_margin))
            gid.append(g)
            jit.append(d)
    sample_batch.jitter = np.array(jit)
    return np.stack(bots), np.stack(tops), np.array(gid)


# ------------------------------------------------------------------ augmentation

def _smooth_noise(n: int, length: int, scale: int, dev) -> torch.Tensor:
    z = torch.randn(n, 1, length // scale + 2, device=dev)
    return F.interpolate(z, size=length, mode="linear", align_corners=False)[:, 0]


def augment(x: torch.Tensor) -> torch.Tensor:
    """x: (N, R, L) ink in [0, 1], nearest-edge row first."""
    n, r, length = x.shape
    dev = x.device
    # edge found a little too deep or too shallow
    off = torch.randint(-2, 3, (n,), device=dev)
    rows = torch.arange(r, device=dev)[None, :] + off[:, None]
    valid = (rows >= 0) & (rows < r)
    x = torch.gather(x, 1, rows.clamp(0, r - 1)[:, :, None].expand(n, r, length)) * valid[:, :, None]
    # frayed edge: extra fibre loss, a few rows deep, varying along the cut
    depth = (_smooth_noise(n, length, 24, dev) * 1.5 + torch.rand(n, 1, device=dev) * 2 - 0.5).clamp(0, 5)
    depth = depth * (torch.rand(n, 1, device=dev) < 0.6)
    x = x * (torch.arange(r, device=dev)[None, :, None] >= depth[:, None, :]).float()
    # ink lost near the cut (toner flaking)
    near = torch.exp(-torch.arange(r, device=dev).float() / (0.5 + 2.5 * torch.rand(n, 1, device=dev)))
    loss = torch.rand(n, 1, device=dev) * 0.6 * (torch.rand(n, 1, device=dev) < 0.5)
    x = x * (1 - loss[:, :, None] * near[:, :, None] * (_smooth_noise(n, length, 8, dev)[:, None, :] > 0))
    # local warp along the strip
    amp = torch.rand(n, 1, device=dev) * 3.0
    disp = _smooth_noise(n, length, 200, dev) * amp
    gx = (torch.arange(length, device=dev)[None, :] + disp) / (length - 1) * 2 - 1
    gy = torch.linspace(-1, 1, r, device=dev)
    grid = torch.stack([gx[:, None, :].expand(n, r, length), gy[None, :, None].expand(n, r, length)], -1)
    x = F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
    # contrast, gamma, binarisation, blur, noise
    gamma = torch.exp(torch.randn(n, 1, 1, device=dev) * 0.3)
    gain = 0.6 + 0.6 * torch.rand(n, 1, 1, device=dev)
    x = (x.clamp(0, 1) ** gamma * gain).clamp(0, 1)
    binar = torch.rand(n, 1, 1, device=dev) < 0.15
    x = torch.where(binar, (x > 0.2 + 0.4 * torch.rand(n, 1, 1, device=dev)).float(), x)
    blur = torch.rand(n, device=dev) < 0.3
    if blur.any():
        k = torch.tensor([0.25, 0.5, 0.25], device=dev)
        k2 = (k[:, None] * k[None, :])[None, None]
        xb = F.conv2d(x[blur][:, None], k2, padding=1)[:, 0]
        x = x.clone()
        x[blur] = xb
    x = x + torch.randn_like(x) * 0.04 * torch.rand(n, 1, 1, device=dev)
    return x.clamp(0, 1)


def damage(b: torch.Tensor, t: torch.Tensor, jitter: torch.Tensor, p: float = 0.5):
    """Real-world damage on positive pairs (model1_reassembly/docs/damage_model.md), in band space.

    b, t: (N, R, L) bottom band of strip k and top band of strip k + 1, nearest row
    first; the top band is offset by `jitter` px (a point at x in b is at x - jitter
    in t). Each kind is applied to a random subset:
      fold-over   a span of ONE edge hidden (blank paper or faint mirrored show-
                  through) with a crease line at its ends: the other edge stays,
                  so the model must learn to give hidden spans no weight
      stamp/sign  coloured strokes crossing the cut, consistent on both sides
      stain       a soft dark blob over the cut, on both sides
      crease      thin dark lines running across one band
      fade        ink density varying slowly along the strip (both sides)
    """
    n, r, length = b.shape
    dev = b.device
    x = torch.arange(length, device=dev).float()[None, None, :]
    rows = torch.arange(r, device=dev).float()[None, :, None]
    b, t = b.clone(), t.clone()

    def pick(prob):
        return (torch.rand(n, device=dev) < prob * p)[:, None, None]

    # fold-over on one side
    c = torch.rand(n, 1, 1, device=dev) * length
    w = (0.05 + 0.3 * torch.rand(n, 1, 1, device=dev)) * length
    span = ((x - c).abs() < w / 2).float()
    crease = (((x - c).abs() - w / 2).abs() < 1.5).float() * 0.6
    ghost = 0.15 * torch.rand(n, 1, 1, device=dev)
    for band, side in ((b, 0), (t, 1)):
        m = pick(0.5) & (torch.rand(n, 1, 1, device=dev) < 0.5) if side == 0 else pick(0.5)
        m = m.float()
        hidden = band.flip(2) * ghost
        band.mul_(1 - m * span).add_(m * (span * hidden + crease))
    # stamp / signature strokes crossing the cut
    m = pick(0.4).float()
    for _ in range(3):
        x0 = torch.rand(n, 1, 1, device=dev) * length
        slope = (torch.rand(n, 1, 1, device=dev) - 0.5) * 6
        thick = 1.5 + 2.5 * torch.rand(n, 1, 1, device=dev)
        inten = 0.35 + 0.55 * torch.rand(n, 1, 1, device=dev)
        sb = ((x - (x0 - slope * rows)).abs() < thick).float() * inten
        st = ((x - (x0 - jitter[:, None, None] + slope * (rows + 1))).abs() < thick).float() * inten
        b.copy_(torch.maximum(b, m * sb))
        t.copy_(torch.maximum(t, m * st))
    # stain over the cut
    m = pick(0.3).float()
    c = torch.rand(n, 1, 1, device=dev) * length
    rad = 20 + 150 * torch.rand(n, 1, 1, device=dev)
    dens = 0.1 + 0.3 * torch.rand(n, 1, 1, device=dev)
    sb = dens * torch.exp(-((x - c) ** 2 + rows ** 2) / (2 * rad ** 2))
    stt = dens * torch.exp(-((x + jitter[:, None, None] - c) ** 2 + (rows + 1) ** 2) / (2 * rad ** 2))
    b.copy_((b + m * sb).clamp(0, 1))
    t.copy_((t + m * stt).clamp(0, 1))
    # crease lines across one band
    for band in (b, t):
        m = pick(0.25).float()
        x0 = torch.rand(n, 1, 1, device=dev) * length
        slope = (torch.rand(n, 1, 1, device=dev) - 0.5) * 20
        line = ((x - (x0 + slope * rows / r)).abs() < 1.0).float() * (0.2 + 0.4 * torch.rand(n, 1, 1, device=dev))
        band.copy_(torch.maximum(band, m * line))
    # ink fade along the strip, the same on both sides
    m = pick(0.4).float()
    f = (0.65 + 0.35 * _smooth_noise(n, length, 300, dev).clamp(-1, 1))[:, None, :]
    f = torch.where(m.bool(), f.clamp(0.25, 1), torch.ones_like(f))
    b.mul_(f)
    t.mul_(torch.roll(f, -0, 2))
    return b.clamp(0, 1), t.clamp(0, 1)


def to_dev(a: np.ndarray, dev) -> torch.Tensor:
    return torch.from_numpy(a).to(dev).float() / 255.0


# ------------------------------------------------------------------ full-strip evaluation

@torch.no_grad()
def embed_full(net: EdgeNet, top: np.ndarray, bot: np.ndarray, width: np.ndarray, dev, batch: int = 48):
    """Embeddings of whole strips: (n, P, D) for tops and bottoms, zero past each strip's end."""
    net.eval()
    n, r, w = top.shape
    w4 = (w + STRIDE - 1) // STRIDE * STRIDE
    et, eb = [], []
    for i in range(0, n, batch):
        t = torch.zeros((min(batch, n - i), r, w4), device=dev)
        b = torch.zeros_like(t)
        t[:, :, :w] = to_dev(top[i:i + batch], dev)
        b[:, :, :w] = to_dev(bot[i:i + batch], dev)
        a, c = net.embed(t, b)
        et.append(a)
        eb.append(c)
    et, eb = torch.cat(et), torch.cat(eb)
    pos = torch.arange(et.shape[1], device=dev)[None, :]
    live = (pos * STRIDE < torch.as_tensor(width, device=dev)[:, None]).float()[:, :, None]
    return et * live, eb * live


def store_eval(net: EdgeNet, store: PageStore, dev, max_shift: int, n_pages: int = 30, seed: int = 0) -> dict:
    """Top-1 of the true successor among same-page strips and among the strips of
    `n_pages` mixed pages, full strips."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(store))[:n_pages]
    tops, bots, widths, page, kk = [], [], [], [], []
    for j, i in enumerate(idx):
        pg = store.pages[i]
        for s in range(len(pg["k"])):
            tops.append(pg["top"][s])
            bots.append(pg["bot"][s])
            widths.append(pg["width"][s])
            page.append(j)
            kk.append(pg["k"][s])
    w = max(t.shape[1] for t in tops)
    T = np.stack([np.pad(t, ((0, 0), (0, w - t.shape[1]))) for t in tops])
    B = np.stack([np.pad(b, ((0, 0), (0, w - b.shape[1]))) for b in bots])
    et, eb = embed_full(net, T, B, np.array(widths), dev)
    S, _ = aligned_scores(eb, et, max_shift)
    S = S.cpu().numpy()
    np.fill_diagonal(S, -np.inf)
    page, kk = np.array(page), np.array(kk)
    same, mixed, n = 0, 0, 0
    for a in range(len(page)):
        succ = np.where((page == page[a]) & (kk == kk[a] + 1))[0]
        if not len(succ):
            continue
        n += 1
        mixed += int(np.argmax(S[a]) == succ[0])
        row = np.where(page == page[a], S[a], -np.inf)
        same += int(np.argmax(row) == succ[0])
    return {"same_page_top1": same / max(n, 1), "mixed_top1": mixed / max(n, 1), "n": n,
            "n_strips": len(page)}


# ------------------------------------------------------------------ training

def _prefetch(fn, n: int):
    """Run `fn` (CPU batch sampling) in a background thread, n batches ahead."""
    import queue
    import threading
    q: queue.Queue = queue.Queue(maxsize=n)

    def work():
        while True:
            q.put(fn())

    threading.Thread(target=work, daemon=True).start()
    while True:
        yield q.get()


def train_a(args) -> None:
    dev = device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tr = PageStore(args.cache, args.val_frac, "train", args.max_pages)
    va = PageStore(args.cache, args.val_frac, "val")
    print(f"train pages {len(tr)} ({len(tr.docs)} docs), val pages {len(va)} ({len(va.docs)} docs)", flush=True)
    net = EdgeNet(rows=tr.pages[0]["top"].shape[1], dim=args.dim, width=args.width).to(dev)
    if args.init:
        net.load_state_dict(torch_load(args.init)["state"])
    if args.channels_last:
        net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    ms = args.train_shift // STRIDE
    amp = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]

    def draw():
        b, t, gid = sample_batch(tr, rng, args.groups, args.per, args.length, args.jitter)
        return b, t, gid, sample_batch.jitter.copy()

    start, resume = 1, Path(str(args.out) + ".resume.pt")
    if getattr(args, "resume", False) and resume.exists():
        # a job stopped by tools/run_pool.py restarts here from its last evaluation, not from step 1
        ck = torch.load(resume, map_location=dev, weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        start = ck["step"] + 1
        print(f"resumed from {resume} at step {ck['step']}", flush=True)
    batches = _prefetch(draw, 4) if args.prefetch else iter(draw, None)
    t0 = time.time()
    loss_sum = torch.zeros((), device=dev)
    for step in range(start, args.steps + 1):
        net.train()
        b, t, gid, jit = next(batches)
        b, t = to_dev(b, dev), to_dev(t, dev)
        if args.damage > 0:
            b, t = damage(b, t, torch.as_tensor(jit, device=dev).float(), args.damage)
        b, t = augment(b), augment(t)
        with torch.autocast("mps", dtype=amp, enabled=amp is not None):
            et, eb = net.embed(t, b)
        # similarities, logit scale and loss in fp32
        S, _ = shifted_scores(eb.float(), et.float(), ms)
        logits = S * net.log_scale.exp()
        ok = ((b.sum((1, 2)) > 3) & (t.sum((1, 2)) > 3)).float()
        y = torch.arange(len(gid), device=dev)
        ce = F.cross_entropy(logits, y, reduction="none") + F.cross_entropy(logits.T, y, reduction="none")
        loss = (ce * ok).sum() / (2 * ok.sum().clamp(min=1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        loss_sum += loss.detach()
        if args.sync_every_step:      # the old loop: a host read of the loss every step
            loss.item()
        if step % 100 == 0:          # the only host sync in the loop
            print(f"step {step} loss {loss_sum.item() / 100:.3f} scale {net.log_scale.exp().item():.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
            loss_sum.zero_()
        if step % args.eval_every == 0 or step == args.steps:
            dt = time.time() - t0
            ev = store_eval(net, va, dev, args.max_shift // STRIDE)
            print(f"  val {ev}", flush=True)
            save(args.out, net, {"variant": "a", "step": step, "val": ev, "args": vars_s(args),
                                 "train_seconds": dt})
            if getattr(args, "resume", False):
                tmp = Path(str(resume) + ".tmp")
                torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "step": step}, tmp)
                tmp.replace(resume)
            t0 += time.time() - t0 - dt          # exclude evaluation from the step rate
    resume.unlink(missing_ok=True)
    total = time.time() - t0
    print(f"trained in {total:.0f}s, {args.steps / total:.2f} steps/s", flush=True)


def vars_s(args) -> dict:
    return {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
            for k, v in vars(args).items() if k != "func"}


def save(path: Path, net: torch.nn.Module, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "cfg": net.cfg, "meta": meta}, path)


def load_edgenet(path: Path, dev) -> EdgeNet:
    ck = torch_load(path)
    net = EdgeNet(**ck["cfg"])
    net.load_state_dict(ck["state"])
    net.meta = ck["meta"]
    return net.to(dev).eval()


def load_pairnet(path: Path, dev) -> PairNet:
    ck = torch_load(path)
    net = PairNet(ck["cfg"]["backbone"], pretrained=False, rows=ck["cfg"]["rows"])
    net.load_state_dict(ck["state"])
    net.meta = ck["meta"]
    return net.to(dev).eval()


@torch.no_grad()
def align_tops(edgenet: EdgeNet, bots: torch.Tensor, wide_tops: torch.Tensor, margin: int) -> torch.Tensor:
    """For each pair, crop the wide top band at EdgeNet's best shift (a multiple of STRIDE)."""
    n, r, length = bots.shape
    _, eb = edgenet.embed(None, bots)
    et, _ = edgenet.embed(wide_tops, None)
    m = margin // STRIDE
    p = eb.shape[1]
    sc = torch.stack([(eb * et[:, m + s:m + s + p]).sum((1, 2)) for s in range(-m, m + 1)], 1)
    s = sc.argmax(1) - m
    idx = (margin + s * STRIDE)[:, None] + torch.arange(length, device=bots.device)[None, :]
    return torch.gather(wide_tops, 2, idx[:, None, :].expand(n, r, length))


def train_b(args) -> None:
    dev = device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    tr = PageStore(args.cache, args.val_frac, "train", args.max_pages)
    print(f"train pages {len(tr)}", flush=True)
    edgenet = load_edgenet(args.edgenet, dev)
    net = PairNet(args.backbone, pretrained=True, rows=tr.pages[0]["top"].shape[1]).to(dev)
    opt = torch.optim.AdamW([{"params": net.trunk.parameters(), "lr": args.lr * 0.3},
                             {"params": list(net.head.parameters()) + [net.bias], "lr": args.lr}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.3, args.lr], total_steps=args.steps,
                                                pct_start=0.05)
    margin = min(args.max_shift, 64)
    t0, hist, accs = time.time(), [], []
    for step in range(1, args.steps + 1):
        net.train()
        b, t, gid = sample_batch(tr, rng, args.groups, args.per, args.length, args.jitter, top_margin=margin)
        b, t = to_dev(b, dev), to_dev(t, dev)
        n = len(gid)
        # negatives: half from the same page (hard), half from anywhere
        perm = torch.from_numpy(rng.permutation(n)).to(dev)
        same = torch.from_numpy(np.array([rng.choice(np.where((gid == gid[i]) & (np.arange(n) != i))[0])
                                          if (gid == gid[i]).sum() > 1 else rng.integers(n)
                                          for i in range(n)])).to(dev)
        neg = torch.where(torch.rand(n, device=dev) < 0.5, same, perm)
        bb = torch.cat([b, b])
        tt = torch.cat([t, t[neg]])
        y = torch.cat([torch.ones(n, device=dev), (neg == torch.arange(n, device=dev)).float()])
        tt = align_tops(edgenet, bb, tt, margin)
        bb, tt = augment(bb), augment(tt)
        logit, _ = net(bb, tt)
        loss = F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        hist.append(loss.item())
        accs.append(((logit > 0).float() == y).float().mean().item())
        if step % 100 == 0:
            print(f"step {step} loss {np.mean(hist[-100:]):.3f} acc {np.mean(accs[-100:]):.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            save(args.out, net, {"variant": "b", "step": step, "args": vars_s(args),
                                 "train_seconds": time.time() - t0})
    print(f"trained in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["a", "b"])
    ap.add_argument("--cache", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--edgenet", type=Path, help="variant b: trained EdgeNet for alignment")
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--jitter", type=int, default=24, help="extra random shift between the two edges (px)")
    ap.add_argument("--train-shift", type=int, default=48, help="shift searched in training (px)")
    ap.add_argument("--max-shift", type=int, default=160, help="rigid shift searched on full strips (px)")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--damage", type=float, default=0.0, help="strength of damage augmentation (0 = off, 1 = full)")
    ap.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none",
                    help="autocast the convolutions (similarities and loss stay fp32)")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--sync-every-step", action="store_true", help="benchmark only: read the loss every step")
    ap.add_argument("--prefetch", action="store_true", help="sample batches in a background thread")
    ap.add_argument("--max-pages", type=int, help="load at most this many cached pages (memory)")
    ap.add_argument("--init", type=Path, help="variant a: start from this EdgeNet checkpoint")
    ap.add_argument("--resume", action="store_true",
                    help="variant a: keep optimiser and sampler state in <out>.resume.pt at every evaluation and "
                         "continue from it when it exists (a job stopped and restarted loses at most --eval-every steps)")
    a = ap.parse_args()
    (train_a if a.variant == "a" else train_b)(a)


if __name__ == "__main__":
    main()

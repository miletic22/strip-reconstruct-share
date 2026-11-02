"""Seam/gap filler: a small U-Net that closes the paper lost at each cut (investigator layer).

Input (per pixel): the strips as a4_compose.py / make_fill_data.py draw them, the
paper cover (1 where some strip has paper), and the editable zone (the gaps plus a
band of BAND px each side, where the frayed cut edge sits). Output: the page.
Only the zone is ever taken from the network; every other pixel stays the scan.
Ink the network adds is shown in red by `paint` (never passed off as scan).

Trained on make_fill_data.py pages (strips at true positions, target = the source
page render). L1 inside the zone, ink pixels weighted up, plus a small L1 outside.

usage (from repo root):
  uv run python model2_readable_page/gap_filler/fill_train.py --train data/stage2_fill/train \
      --dev data/stage2_fill/dev --out runs/stage2/fill_pilot
"""
from __future__ import annotations

import argparse
import glob
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from strip.weights import torch_load

ROOT = Path(__file__).resolve().parents[2]
BAND = 5                    # cut damage reaches ~5 px into the paper (measured on dev pages)
P = 256


def zone_of(cover: np.ndarray) -> np.ndarray:
    gap = (cover == 0).astype(np.uint8)
    return cv2.dilate(gap, np.ones((1, 2 * BAND + 1), np.uint8))       # gaps run down the page


def to_input(img: np.ndarray, cover: np.ndarray) -> np.ndarray:
    return np.stack([img.astype(np.float32) / 255, (cover > 0).astype(np.float32),
                     zone_of(cover).astype(np.float32)])


class Pages(Dataset):
    def __init__(self, folder: Path, k: int, seed: int = 0, real: list[str] | None = None, real_frac: float = 0.0):
        folders = [folder] if isinstance(folder, Path) else folder        # one folder or several
        self.bases = sorted(f[:-len("_in.png")] for d in folders for f in glob.glob(str(d / "*_in.png")))
        self.real, self.real_frac = real or [], real_frac                # real pages, drawn with probability real_frac
        self.k, self.rng = k, random.Random(seed)

    def __len__(self):
        return len(self.bases) * 4

    def __getitem__(self, i):
        b = self.bases[i % len(self.bases)]
        if self.real and np.random.rand() < self.real_frac:
            b = self.real[np.random.randint(len(self.real))]
        img = cv2.imread(b + "_in.png", 0); cov = cv2.imread(b + "_cover.png", 0); tgt = cv2.imread(b + "_target.png", 0)   # render aligned to the strips (fill_align.py)
        H, W = img.shape
        ink = np.argwhere(tgt[::8, ::8] < 128) * 8                       # patches centred near text
        xs, ys = [], []
        for _ in range(self.k):
            if len(ink) and np.random.rand() < 0.9:
                cy, cx = ink[np.random.randint(len(ink))]
            else:
                cy, cx = np.random.randint(H), np.random.randint(W)
            y0 = int(np.clip(cy - P // 2, 0, H - P)); x0 = int(np.clip(cx - P // 2, 0, W - P))
            xs.append(to_input(img[y0:y0 + P, x0:x0 + P], cov[y0:y0 + P, x0:x0 + P]))
            ys.append(tgt[y0:y0 + P, x0:x0 + P].astype(np.float32)[None] / 255)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        ch = [c, 2 * c, 4 * c, 8 * c]
        self.down = nn.ModuleList([block(3, ch[0]), block(ch[0], ch[1]), block(ch[1], ch[2]), block(ch[2], ch[3])])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(3)])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in range(3)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < 3:
                skips.append(x); x = F.max_pool2d(x, 2)
        for i in reversed(range(3)):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return torch.sigmoid(self.out(x))


def loss_fn(pred, x, y):
    zone = x[:, 2:3]
    w = 1 + 0.5 * (y < 0.5).float()          # heavier ink weights made it paint grey where unsure
    lz = (w * zone * (pred - y).abs()).sum() / (zone.sum() + 1)
    lo = ((1 - zone) * (pred - y).abs()).mean()
    return lz + 0.1 * lo


@torch.no_grad()
def fill_page(model, img: np.ndarray, cover: np.ndarray, dev, tile=768, overlap=64) -> np.ndarray:
    """Whole page through the net in tiles; returns the page with only the zone replaced."""
    x = torch.from_numpy(to_input(img, cover))[None]
    H, W = img.shape
    out = np.zeros((H, W), np.float32); wsum = np.zeros((H, W), np.float32)
    step = tile - overlap
    for y0 in range(0, max(1, H - overlap), step):
        for x0 in range(0, max(1, W - overlap), step):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            ya, xa = max(0, y1 - tile), max(0, x1 - tile)
            t = x[:, :, ya:y1, xa:x1]
            ph, pw = (-t.shape[2]) % 8, (-t.shape[3]) % 8
            t = F.pad(t, (0, pw, 0, ph), value=1.0)
            p = model(t.to(dev))[0, 0, :y1 - ya, :x1 - xa].float().cpu().numpy()
            out[ya:y1, xa:x1] += p; wsum[ya:y1, xa:x1] += 1
    pred = (255 * out / np.maximum(wsum, 1)).clip(0, 255).astype(np.uint8)
    zone = zone_of(cover) > 0
    return np.where(zone, pred, img), zone


def paint(img: np.ndarray, filled: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """RGB page: scan pixels grey; ink the network added (zone, darker than the
    input by > 40) in red, its strength following the predicted darkness."""
    rgb = cv2.cvtColor(filled, cv2.COLOR_GRAY2BGR)
    base = np.where(img == 236, 255, img).astype(np.int16)                 # a gap counts as paper
    added = zone & (filled.astype(np.int16) < base - 40)
    a = (1 - filled[added].astype(np.float32) / 255)[:, None]
    red = np.array([40, 30, 230], np.float32)                               # BGR
    rgb[added] = (255 * (1 - a) + red * a).clip(0, 255).astype(np.uint8)
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/stage2_fill/train")
    ap.add_argument("--dev", default="data/stage2_fill/dev")
    ap.add_argument("--out", default="runs/stage2/fill_pilot")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--init", default="", help="checkpoint to continue from")
    ap.add_argument("--real", default="", help="folder of real pairs (d2_pairs.py)")
    ap.add_argument("--real_train", default="", help="comma list of real page names to train on")
    ap.add_argument("--real_frac", type=float, default=0.5)
    ap.add_argument("--dev_real", default="", help="comma list of real page names to report on")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = UNet()
    if a.init:
        model.load_state_dict(torch_load(ROOT / a.init))
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    real = [str(ROOT / a.real / n) for n in a.real_train.split(",") if n] if a.real else []
    tr = Pages([ROOT / d for d in a.train.split(",")], k=8, real=real, real_frac=a.real_frac)
    print(f"training pages {len(tr.bases)}", flush=True)
    dv = Pages(ROOT / a.dev, k=8, seed=1)
    dv_batches = [dv[i] for i in range(0, len(dv.bases))]                  # one batch of patches per dev page
    log = open(out / "train.log", "a")
    step, t0, tot = 0, time.time(), 0.0
    while step < a.steps:
        for X, Y in DataLoader(tr, batch_size=2, shuffle=True, num_workers=8):
            X = X.flatten(0, 1).to(dev); Y = Y.flatten(0, 1).to(dev)
            loss = loss_fn(model(X), X, Y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            step += 1; tot += loss.item()
            if step % 250 == 0:
                model.eval()
                with torch.no_grad():
                    dl = []
                    for Xd, Yd in dv_batches:
                        Xd, Yd = Xd.to(dev), Yd.to(dev)
                        pd = model(Xd); z = Xd[:, 2:3]
                        base = torch.where(Xd[:, :1] > 0.92, torch.ones_like(Yd), Xd[:, :1])  # gap as paper
                        dl.append(((z * (pd - Yd).abs()).sum() / z.sum()).item())
                        dl.append(((z * (base - Yd).abs()).sum() / z.sum()).item())
                model.train()
                msg = (f"step {step} loss {tot / 250:.4f} dev zone L1 net {np.mean(dl[0::2]):.4f} "
                       f"(leave gap blank {np.mean(dl[1::2]):.4f}) {time.time() - t0:.0f}s")
                print(msg, flush=True); log.write(msg + "\n"); log.flush(); tot = 0.0
                torch.save(model.state_dict(), out / "fill.pt")
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()

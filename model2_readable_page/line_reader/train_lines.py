"""Pilot recogniser for cut-damaged text lines (model2_readable_page/docs/readable_pdf_investigation.md §6.1, pivot).

A small CRNN (conv stack -> BiLSTM -> CTC) trained from scratch on the line
images of make_lines.py: simulated shreds placed at oracle positions with
lengthwise jitter, Stage 1 ink map or luminance, plus a share of clean lines.
Lines whose ink rendering lost most of the print (coloured text, which the ink
map's chroma gate removes) are left out of training: their labels cannot be read.

usage (from repo root):
  uv run python model2_readable_page/line_reader/train_lines.py --train data/stage2_lines/train_a,... \
      --dev data/stage2_lines/dev --out runs/stage2/rec_pilot
Model and logs go to --out (runs/ is gitignored).
"""
from __future__ import annotations

import argparse
import json
import math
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
H = 32                     # make_lines stores 48 px; scaled down on load (GPU time is the limit)
MAX_W = 1100


def ink_amount(im: np.ndarray) -> float:
    return float((255 - im.astype(np.float32)).sum())


def is_heldout(page_id: str) -> bool:
    """EdgeNet's validation documents, where the kill-test dev pages come from."""
    import hashlib
    doc = page_id.split("/")[0].rsplit("_p", 1)[0]
    return int(hashlib.sha1(doc.encode()).hexdigest(), 16) % 1000 / 1000 < 0.12


def load_rows(dirs: list[Path], clean_share: float, rng: random.Random,
              exclude_heldout: bool = False) -> list[tuple[Path, str]]:
    out = []
    for d in dirs:
        rows = [json.loads(l) for l in open(d / "labels.jsonl")]
        if exclude_heldout:
            rows = [r for r in rows if not is_heldout(r["page"])]
        by_line = {}
        for r in rows:
            by_line.setdefault((r["page"], r["line"]), {})[r["render"]] = r
        for g in by_line.values():
            c = g.get("clean") or g.get("clum")      # faded-ink reference: clean, else the luminance compose crop
            for name, r in g.items():
                if name == "clean":
                    if rng.random() < clean_share:
                        out.append((d / "img" / r["file"], r["text"]))
                    continue
                ref = d / "img" / c["file"] if c and c is not r else None
                out.append((d / "img" / r["file"], r["text"], ref))
    return out


class Lines(Dataset):
    def __init__(self, rows, charset, train: bool):
        self.rows, self.train = rows, train
        self.idx = {c: i + 1 for i, c in enumerate(charset)}     # 0 = CTC blank

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = cv2.imread(str(r[0]), cv2.IMREAD_GRAYSCALE)
        if im.shape[0] != H:
            im = cv2.resize(im, (max(8, round(im.shape[1] * H / im.shape[0])), H), interpolation=cv2.INTER_AREA)
        if self.train and im.shape[1] > MAX_W:                   # training only (GPU memory): squeeze,
            im = cv2.resize(im, (MAX_W, H), interpolation=cv2.INTER_AREA)   # so the label still fits
        if self.train:
            im = augment(im)
        x = torch.from_numpy(1.0 - im.astype(np.float32) / 255.0)[None]
        y = [self.idx[c] for c in r[1] if c in self.idx]
        return x, torch.tensor(y, dtype=torch.long), i


def augment(im: np.ndarray) -> np.ndarray:
    rng = np.random
    if rng.rand() < 0.5:                                         # width scale
        w = max(8, int(im.shape[1] * rng.uniform(0.85, 1.15)))
        im = cv2.resize(im, (w, H), interpolation=cv2.INTER_AREA)
    if rng.rand() < 0.3:
        im = cv2.GaussianBlur(im, (3, 3), rng.uniform(0.3, 1.0))
    if rng.rand() < 0.5:                                         # contrast / paper level
        a, b = rng.uniform(0.7, 1.1), rng.uniform(-10, 25)
        im = np.clip(im.astype(np.float32) * a + b + (255 - 255 * a), 0, 255).astype(np.uint8)
    if rng.rand() < 0.3:
        im = np.clip(im + rng.normal(0, 6, im.shape), 0, 255).astype(np.uint8)
    if rng.rand() < 0.3:                                         # small vertical offset
        d = rng.randint(-3, 4)
        im = np.roll(im, d, axis=0)
    return im


def collate(batch):
    xs, ys, ids = zip(*batch)
    w = max(x.shape[-1] for x in xs)
    w = int(math.ceil(w / 256) * 256)                            # few distinct shapes: MPS caches per shape
    X = torch.zeros(len(xs), 1, H, w)
    for k, x in enumerate(xs):
        X[k, :, :, :min(w, x.shape[-1])] = x[..., :w]
    return X, list(ys), [min(w, x.shape[-1]) for x in xs], list(ids)


class CRNN(nn.Module):
    """Conv stack down to height 1 and width/4, then 2 BiLSTM layers."""

    def __init__(self, n_out: int, c: int = 48, hidden: int = 256):
        super().__init__()

        def blk(i, o, pool):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                    nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)] + (
                [nn.MaxPool2d(pool)] if pool else [])
        self.cnn = nn.Sequential(*blk(1, c, (2, 2)), *blk(c, 2 * c, (2, 2)), *blk(2 * c, 4 * c, (2, 1)),
                                 *blk(4 * c, 4 * c, (2, 1)), *blk(4 * c, 6 * c, (H // 16, 1)))
        self.rnn = nn.LSTM(6 * c, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(2 * hidden, n_out)

    def forward(self, x):
        f = self.cnn(x)                                          # B, C, 1, W/4
        f = f.squeeze(2).transpose(1, 2)
        f, _ = self.rnn(f)
        return self.fc(f)                                        # B, T, n_out


def decode(logp: torch.Tensor, lens: list[int], charset: str) -> list[str]:
    best = logp.argmax(-1).cpu().numpy()
    out = []
    for b, n in zip(best, lens):
        s, prev = [], 0
        for k in b[:n]:
            if k != prev and k != 0:
                s.append(charset[k - 1])
            prev = k
        out.append("".join(s))
    return out


def cer(h: str, r: str) -> float:
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(h, r) / max(1, len(r))


@torch.no_grad()
def evaluate(model, rows, charset, dev, bs=48):
    model.eval()
    dl = DataLoader(Lines(rows, charset, False), batch_size=bs, collate_fn=collate, num_workers=4)
    hyps = [""] * len(rows)
    for X, _, ws, ids in dl:
        lp = model(X.to(dev)).log_softmax(-1)
        for i, h in zip(ids, decode(lp, [w // 4 for w in ws], charset)):
            hyps[i] = h
    model.train()
    return hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="comma list of make_lines.py output dirs")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", default="runs/stage2/rec_pilot")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clean_share", type=float, default=0.15)
    ap.add_argument("--exclude_heldout", action="store_true",
                    help="leave out the dev documents (the training sets were made from all training PDFs)")
    ap.add_argument("--init", default="", help="checkpoint to fine-tune from (its charset is kept)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use this many lines")
    ap.add_argument("--min_ink", type=float, default=0.35, help="drop lines keeping < this share of the clean ink")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    torch.manual_seed(0)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    raw = load_rows([ROOT / d for d in a.train.split(",")], a.clean_share, rng, a.exclude_heldout)
    rows, dropped = [], 0
    for r in raw:
        if len(r) == 3 and r[2] is not None:
            ci = ink_amount(cv2.imread(str(r[2]), cv2.IMREAD_GRAYSCALE))
            if ci > 0 and ink_amount(cv2.imread(str(r[0]), cv2.IMREAD_GRAYSCALE)) < a.min_ink * ci:
                dropped += 1
                continue
        rows.append(r)
    if a.limit:
        rows = rng.sample(rows, a.limit)
    init = torch_load(ROOT / a.init) if a.init else None
    charset = init["charset"] if init else "".join(sorted({c for r in rows for c in r[1]}))
    (out / "charset.txt").write_text(charset)
    dev_rows = load_rows([ROOT / a.dev], 1.0, random.Random(0))
    if a.limit:
        dev_rows = dev_rows[:a.limit // 4]
    print(f"train lines {len(rows)} (dropped {dropped} faded), charset {len(charset)}, dev lines {len(dev_rows)}",
          flush=True)

    ds = Lines(rows, charset, True)
    model = CRNN(len(charset) + 1)
    if init:
        model.load_state_dict(init["model"])
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(rows) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    log = open(out / "train.log", "a")
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        dl = DataLoader(ds, batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=8,
                        persistent_workers=False, drop_last=True)
        tot = 0.0
        for X, ys, ws, _ in dl:
            T = [w // 4 for w in ws]
            keep = [k for k, y in enumerate(ys) if 0 < len(y) <= T[k] // 2]
            if not keep:
                continue
            X = X[keep].to(dev)
            ys = [ys[k] for k in keep]; T = [T[k] for k in keep]
            lp = model(X).log_softmax(-1).transpose(0, 1).float().cpu()   # T, B, C (CTC on CPU)
            loss = ctc(lp, torch.cat(ys), torch.tensor(T), torch.tensor([len(y) for y in ys]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); step += 1
            tot += loss.item()
            if step % 50 == 0 and dev.type == "mps":
                torch.mps.empty_cache()
            if step % 200 == 0:
                msg = f"ep {ep} step {step}/{steps} loss {tot / 200:.3f} {time.time() - t0:.0f}s"
                print(msg, flush=True); log.write(msg + "\n"); log.flush(); tot = 0.0
        hyps = evaluate(model, dev_rows, charset, dev)
        by = {}
        for r, h in zip(dev_rows, hyps):
            by.setdefault(r[0].stem.rsplit("_", 1)[1], []).append(cer(h, r[1]))
        msg = f"epoch {ep} dev line CER " + " ".join(f"{k} {np.mean(v):.3f}" for k, v in sorted(by.items()))
        print(msg, flush=True); log.write(msg + "\n"); log.flush()
        torch.save({"model": model.state_dict(), "charset": charset}, out / "model.pt")


if __name__ == "__main__":
    main()

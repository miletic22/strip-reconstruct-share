"""Feed direction from the letters themselves: a small CNN on windows of each strip.

In a normal-feed strip the text lines cross the strip, so on the strip as read (long axis
horizontal) the letters lie on their side; in a sideways strip they stand upright or upside
down. Hand-made profile features (strip.feed) miss this on strips with one word or a heading;
the letter shapes do not.

Windows: the strip's ink scaled to H rows across the strip, cut into windows of W columns along
it; up to N_WIN windows per strip, the most inked first. A strip's log-odds of sideways is the
mean of its windows' logits. Training: the training-side sets only (strip.feed.TRAIN), each
window also turned 180 degrees (strips come either way up). Blank strips get NaN.

    uv run python -m strip.feed_net train     # -> models/feed_net.pt
    uv run python -m strip.feed_net eval      # -> runs/sideways/feed_net.json
    uv run python -m strip.feed_net eval-set <dataset> normal|sideways <out.json>   # one set
    uv run python -m strip.feed_net train <sets.json> <out.pt> [<cache_dir>]        # other training sets
    ... [--model <feed_net.pt>]   (eval, eval-set: another detector)
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .feed import DEV, MIXED, TEST, TRAIN
from .weights import torch_load

H, W, N_WIN = 32, 256, 6
MODEL = Path("models/feed_net.pt")
CACHE = Path("runs/sideways/feed_win")


def windows(p) -> np.ndarray:
    ink = p.ink_any
    if (ink > 0.5).sum() < 200:
        return np.zeros((0, H, W), np.uint8)
    h, L = ink.shape
    Ls = max(W, int(round(L * H / h)))
    s = cv2.resize(ink.astype(np.float32), (Ls, H), interpolation=cv2.INTER_AREA)
    n = Ls // W
    wins = s[:, :n * W].reshape(H, n, W).transpose(1, 0, 2)
    if Ls > n * W:
        wins = np.concatenate([wins, s[None, :, Ls - W:]])
    mass = wins.reshape(len(wins), -1).sum(1)
    keep = np.argsort(-mass)[:N_WIN]
    keep = keep[mass[keep] > 0.002 * H * W]
    return (np.clip(wins[keep], 0, 1) * 255).astype(np.uint8)


def dataset_windows(ds: str, cache_dir: Path | None = None):
    """Windows of every strip in ds, cached under cache_dir (default CACHE) by strip.dscache."""
    from .dscache import cache_file, check_ids, savez_atomic
    c = cache_file(CACHE if cache_dir is None else cache_dir, ds)
    if c.exists():
        z = np.load(c)
        check_ids(z["ids"], ds, c)
        return [str(i) for i in z["ids"]], z["X"], z["owner"]
    from .contract import load_manifest
    from .pieces import load_dataset
    pieces = load_dataset(Path(ds), load_manifest(Path(ds)), workers=4)
    with ProcessPoolExecutor(8) as ex:
        ws = list(ex.map(windows, pieces, chunksize=32))
    X = np.concatenate([w for w in ws if len(w)] or [np.zeros((0, H, W), np.uint8)])
    owner = np.concatenate([np.full(len(w), k) for k, w in enumerate(ws)]).astype(np.int64)
    ids = [p.id for p in pieces]
    c.parent.mkdir(parents=True, exist_ok=True)
    savez_atomic(c, ids=np.array(ids), X=X, owner=owner)
    return ids, X, owner


class FeedNet(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(c(1, 32), c(32, 32), nn.MaxPool2d(2), c(32, 64), c(64, 64), nn.MaxPool2d(2), c(64, 128),
                               nn.MaxPool2d(2), c(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1))

    def forward(self, x):
        return self.f(x).squeeze(1)


def _dev():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train(epochs: int = 12, batch: int = 256, seed: int = 0, sets: dict | None = None, out: Path | None = None,
          cache_dir: Path | None = None) -> None:
    """sets: dataset -> 0 (normal feed) / 1 (sideways), default strip.feed.TRAIN; out: default MODEL."""
    sets, out = sets or TRAIN, out or MODEL
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for ds, v in sets.items():
        _, X, _ = dataset_windows(ds, cache_dir)
        Xs.append(X)
        ys.append(np.full(len(X), v, np.float32))
    X, y = np.concatenate(Xs), np.concatenate(ys)
    dev = _dev()
    net = FeedNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * (len(X) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    net.train()
    k = 0
    for ep in range(epochs):
        order = rng.permutation(len(X))
        tot = 0.0
        for b in range(len(X) // batch):
            i = order[b * batch:(b + 1) * batch]
            xb = torch.from_numpy(X[i]).float().div(255).unsqueeze(1)
            turn = torch.from_numpy(rng.random(len(i)) < 0.5)
            xb[turn] = xb[turn].flip(2, 3)
            loss = nn.functional.binary_cross_entropy_with_logits(net(xb.to(dev)), torch.from_numpy(y[i]).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            k += 1
        print(f"epoch {ep + 1}/{epochs}: loss {tot / (len(X) // batch):.4f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "H": H, "W": W, "n_win": N_WIN, "train_sets": list(sets),
                "epochs": epochs, "seed": seed, "windows": int(len(X))}, out)


@torch.no_grad()
def window_logits(X: np.ndarray, net=None, batch: int = 1024) -> np.ndarray:
    dev = _dev()
    if net is None:
        net = FeedNet().to(dev)
        net.load_state_dict(torch_load(MODEL, map_location=dev)["state"])
    net.eval()
    out = []
    for b in range(0, len(X), batch):
        xb = torch.from_numpy(X[b:b + batch]).float().div(255).unsqueeze(1).to(dev)
        out.append(((net(xb) + net(xb.flip(2, 3))) / 2).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def strip_logodds(n_strips: int, X: np.ndarray, owner: np.ndarray, net=None) -> np.ndarray:
    """Per strip: mean window logit (sideways > 0); NaN for strips without inked windows."""
    lg = window_logits(X, net)
    s = np.bincount(owner, lg, n_strips)
    c = np.bincount(owner, minlength=n_strips)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def pile_decision(lo: np.ndarray) -> dict:
    lo = lo[np.isfinite(lo)]
    share = float((lo > 0).mean()) if len(lo) else 0.0
    kind = "mixed" if MIXED[0] < share < MIXED[1] else ("sideways" if share >= MIXED[1] else "normal")
    return {"feed": kind, "sideways_share": round(share, 4), "inked_strips": int(len(lo))}


def evaluate() -> dict:
    res = {"model": str(MODEL), "sets": {}}
    for ds, v in {**TRAIN, **DEV, **TEST}.items():
        ids, X, owner = dataset_windows(ds)
        lo = strip_logodds(len(ids), X, owner)
        ok = np.isfinite(lo)
        role = "train" if ds in TRAIN else ("dev" if ds in DEV else "test")
        res["sets"][ds] = {"truth": "sideways" if v else "normal", "role": role,
                           "strip_accuracy": round(float(((lo[ok] > 0) == bool(v)).mean()), 4),
                           "wrong": int(((lo[ok] > 0) != bool(v)).sum()), **pile_decision(lo)}
        print(ds, res["sets"][ds], flush=True)
    Path("runs/sideways/feed_net.json").write_text(json.dumps(res, indent=1))
    return res


def evaluate_set(ds: str, truth: str, out: Path) -> dict:
    """evaluate() for one dataset whose strips were all fed one way."""
    ids, X, owner = dataset_windows(ds)
    lo = strip_logodds(len(ids), X, owner)
    ok = np.isfinite(lo)
    v = truth == "sideways"
    res = {"model": str(MODEL), "set": ds, "truth": truth,
           "strip_accuracy": round(float(((lo[ok] > 0) == v).mean()), 4),
           "wrong": int(((lo[ok] > 0) != v).sum()), **pile_decision(lo)}
    out.write_text(json.dumps(res, indent=1))
    print(res, flush=True)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if "--model" in sys.argv:                 # another detector, e.g. models/feed_net_r2.pt
        k = sys.argv.index("--model")
        MODEL = Path(sys.argv[k + 1])
        del sys.argv[k:k + 2]
    if cmd == "train" and len(sys.argv) > 2:
        # train <sets.json> <out.pt> [<cache_dir>]: sets.json maps dataset -> 0 normal / 1 sideways
        train(sets=json.loads(Path(sys.argv[2]).read_text()), out=Path(sys.argv[3]),
              cache_dir=Path(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif cmd == "train":
        train()
    elif cmd == "eval-set":
        evaluate_set(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        evaluate()

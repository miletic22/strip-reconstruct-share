"""Double-sided pages: score both sides of every strip and combine them.

    python -m strip.duplex view <duplex dataset>              # <dataset>_back: the backs as a dataset
    python -m strip.duplex combine <front.npz> <back.npz> <out.npz> [--back-dataset <dataset>_back]

A duplex dataset (strip.shredder --duplex) has every strip's back scan in
pieces_back/, under the same id. Turned over its long axis, a strip's back reads
normally but its two cut edges trade places, so the backs of a page run in the
opposite order: j directly follows i on the front exactly when i directly follows
j on the back, for the same views (a strip lying upside down lies upside down on
both sides). Taking the two sides as independent evidence,

    llr(i -> j) = llr_front(i -> j) + llr_back(j -> i),   L = llr + logit(1 / (m - 1))

so the solvers and the evaluation run on the combined file unchanged. A back
with no ink carries no evidence about its neighbours, only noise, so with the
back dataset given, pairs where either back is blank keep the front's llr alone.

The two sides are not independent: both edges of a strip come from one cut, with
one tear line, one strip width and one scan. Fitted on a duplex development set
(runs/duplex/dev_weights.json, logistic regression on pairs inked on both
sides), each side's llr gets weight ~0.5, so the plain sum above overstates the
evidence about twofold. `--weights` (default: that file, when it exists) uses
    llr(i -> j) = w_f llr_front(i -> j) + w_b llr_back(j -> i)
for pairs inked on both sides. Orders barely change; probabilities do.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def back_view(ds: Path) -> Path:
    """<ds>_back: a dataset in the contract whose pieces are the back scans."""
    ds = Path(ds)
    out = ds.with_name(ds.name + "_back")
    out.mkdir(exist_ok=True)
    man = json.loads((ds / "manifest.json").read_text())
    man["pieces"] = [{"id": e["id"], "file": e["back_file"]} for e in man["pieces"]]
    man["scenario"] = {**man["scenario"], "side": "back"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    link = out / "pieces_back"
    if not link.exists():
        link.symlink_to((ds / "pieces_back").resolve())
    shutil.copy(ds / "ground_truth.json", out / "ground_truth.json")   # same ids; orders run the other way
    return out


BLANK_INK = 0.001          # share of dark pixels below which a back counts as blank (chosen on runs/duplex/sr_dev_duplex)
EDGE_PX = 16               # measured away from the cut edges, whose crushed fibres read as ink


def inked_backs(back_ds: Path, ids: list[str], flips: bool) -> np.ndarray:
    """Per node: does the back scan carry ink."""
    from .contract import load_manifest
    from .pieces import load_dataset
    pieces = {p.id: p for p in load_dataset(back_ds, load_manifest(back_ds), workers=8)}
    def inked(ink: np.ndarray) -> bool:
        m = min(EDGE_PX, (len(ink) - 1) // 3)          # narrow slivers keep their middle third
        return bool((ink[m:len(ink) - m] > 0.5).mean() >= BLANK_INK)
    ink = np.array([inked(pieces[p].ink) for p in ids])
    return np.repeat(ink, 2) if flips else ink


DEV_WEIGHTS = Path("runs/duplex/dev_weights.json")


def combine(front: Path, back: Path, out: Path, back_ds: Path | None = None,
            weights: tuple[float, float] | None = None) -> None:
    f, b = dict(np.load(front)), dict(np.load(back))
    if not np.array_equal(f["ids"], b["ids"]) or bool(f["flips"]) != bool(b["flips"]):
        raise ValueError("front and back compat files must cover the same pieces and views")
    m = len(f["llr"])
    lf, lb = f["llr"].astype(np.float64), b["llr"].astype(np.float64).T
    wf, wb = weights or (1.0, 1.0)
    both = np.ones(lf.shape, bool)
    if back_ds is not None:
        ink = inked_backs(back_ds, [str(x) for x in f["ids"]], bool(f["flips"]))
        both = ink[:, None] & ink[None, :]
    llr = np.where(both, wf * lf + wb * lb, lf)
    L = llr + np.log(1.0 / max(m - 1, 2) / (1 - 1.0 / max(m - 1, 2)))
    np.fill_diagonal(llr, -1e4)
    np.fill_diagonal(L, -1e4)
    z = {k: f[k] for k in ("ids", "views_flipped", "flips", "model")}
    z["model"] = np.array(str(f["model"]) + "+back")
    z["L"], z["llr"] = L.astype(np.float32), llr.astype(np.float32)
    z["S_edge"] = (f["S_edge"] + b["S_edge"].T).astype(np.float32)
    z["S_pair"] = np.full((m, m), np.nan, np.float32)          # EdgeNet only
    np.savez(out, **z)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("view")
    v.add_argument("dataset", type=Path)
    c = sub.add_parser("combine")
    c.add_argument("front", type=Path)
    c.add_argument("back", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--back-dataset", type=Path, help="the <dataset>_back view: blank backs add nothing")
    c.add_argument("--weights", type=float, nargs=2, metavar=("W_FRONT", "W_BACK"),
                   help=f"side weights (default: {DEV_WEIGHTS} if it exists, else 1 1)")
    a = ap.parse_args()
    if a.cmd == "view":
        print(back_view(a.dataset))
    else:
        w = a.weights
        if w is None and DEV_WEIGHTS.exists():
            d = json.loads(DEV_WEIGHTS.read_text())
            w = (d["w_front"], d["w_back"])
        combine(a.front, a.back, a.out, a.back_dataset, w)


if __name__ == "__main__":
    main()

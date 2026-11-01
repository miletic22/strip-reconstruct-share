"""Pages fed sideways: the cuts run along the text lines instead of across them.

Same 59 Serbian test pages and the same simulator settings and seed as the paper's
4 mm test set (runs/deep/sr_test_4mm), but every page is turned 90° before it is
shredded, so each strip holds a slice of one or two text lines over its whole length
(about 74 strips per A4 page, each 210 mm long, instead of 52 strips 297 mm long).

    uv run python model1_reassembly/sideways_feed/sideways_feed.py make      # rotated PDFs + shredded set
    uv run python -m strip.deep.compat runs/deep/sr_test_4mm_sideways runs/compat/sr_test_4mm_sideways.npz \
        --edgenet models/deep/edgenet_s0.pt --calibration models/deep/calibration_s0tta.json
    uv run python model1_reassembly/sideways_feed/sideways_feed.py eval      # -> runs/global_solve/sideways.json

v1: EdgeNet v1 as it is (it never saw a sideways-fed page in training).
sideways_ft: EdgeNet v1 fine-tuned 3,000 steps on half upright, half sideways Serbian
training pages and recalibrated on their held-out documents:
    uv run python -m strip.deep.bands data/sr_gov_pdfs/train --out runs/deep/cache/sr_sideways \
        --real-copies 2 --relayouts 2 --sideways 0.5 --workers 10 --seed 5
    uv run python -m strip.deep.train a --cache runs/deep/cache/sr_sideways --init models/deep/edgenet_s0.pt \
        --out models/deep/edgenet_s0_sideways.pt --steps 3000 --lr 5e-4 --prefetch
    uv run python -m strip.deep.calibrate --cache runs/deep/cache/sr_sideways \
        --edgenet models/deep/edgenet_s0_sideways.pt --out models/deep/calibration_s0_sideways.json
then deep.compat with that pair on both test sets (-> runs/compat/*_ftside.npz).
sideways_cal: the same model recalibrated on the sideways pages of the held-out documents only
(runs/deep/cache/sr_sideways_only: symlinks to the sideways entries of sr_sideways, same document split):
    uv run python -m strip.deep.calibrate --cache runs/deep/cache/sr_sideways_only \
        --edgenet models/deep/edgenet_s0_sideways.pt --out models/deep/calibration_s0_sideways_only.json --pages 15
    uv run python -m strip.deep.compat --recalibrate runs/compat/sr_test_4mm_sideways_ftside.npz \
        runs/deep/sr_test_4mm_sideways runs/compat/sr_test_4mm_sideways_ftside_cal.npz \
        --calibration models/deep/calibration_s0_sideways_only.json
claimed_vs_actual: each strip's top-ranked successor, its calibrated probability against whether it is right.
Join kinds: ink along the cut, as strip.shredder.cut_kind (text >= 1%, sparse > 0, blank)."""
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pymupdf

from strip.benchmark import order_accuracy
from strip.contract import GroundTruth, load_manifest
from strip.global_solve import Compat, Settings, order_nodes
from strip.pieces import _load_one
from strip.shredder import Params, shred

BASE = Path("runs/deep/sr_test_4mm")
OUT = Path("runs/deep/sr_test_4mm_sideways")
PDFS = Path("runs/deep/sr_test_4mm_sideways_pdfs")
SETS = {"v1/upright_feed": (BASE, Path("runs/compat/sr_test_4mm.npz")),
        "v1/sideways_feed": (OUT, Path("runs/compat/sr_test_4mm_sideways.npz")),
        "sideways_ft/upright_feed": (BASE, Path("runs/compat/sr_test_4mm_ftside.npz")),
        "sideways_ft/sideways_feed": (OUT, Path("runs/compat/sr_test_4mm_sideways_ftside.npz")),
        "sideways_ft+sideways_cal/sideways_feed": (OUT, Path("runs/compat/sr_test_4mm_sideways_ftside_cal.npz"))}


def make() -> None:
    g = json.loads((BASE / "generator_params.json").read_text())
    PDFS.mkdir(parents=True, exist_ok=True)
    pdfs = []
    for src in map(Path, g["pdfs"]):
        doc = pymupdf.open(src)
        for page in doc:
            page.set_rotation((page.rotation + 90) % 360)
        f = PDFS / src.name
        doc.save(f)
        pdfs.append(f)
    names = {f.name for f in fields(Params)}
    p = Params(**{k: v for k, v in g.items() if k in names})
    gt = shred(pdfs, OUT, p, 8, "none")
    print(f"{len(pdfs)} pages -> {len(gt.pieces)} pieces in {OUT}")


def evaluate(ds: Path, npz: Path) -> dict:
    z = np.load(npz)
    ids = [str(x) for x in z["ids"]]
    pos = {p: k for k, p in enumerate(ids)}
    gt = GroundTruth.load(ds / "ground_truth.json")
    ink = {}
    for e in load_manifest(ds)["pieces"]:
        q = _load_one((e["id"], ds / e["file"]))
        ink[q.id] = float((q.ink > 0.5).mean())
    blank = {p: ink[p] < 0.002 for p in ids}
    L = np.where(np.isfinite(z["L"]), z["L"], -1e4).astype(np.float64)
    np.fill_diagonal(L, -1e4)
    pages = {pid: [s for s in pg.strip_ids if s is not None] for pid, pg in gt.pages.items()}
    cuts = json.loads((ds / "cuts.json").read_text())
    joins = [(a, b) for s in pages.values() for a, b in zip(s, s[1:])]
    best = L.argmax(1)
    hit = np.array([best[pos[a]] == pos[b] for a, b in joins])
    inked = np.array([not blank[a] and not blank[b] for a, b in joins])
    kind = np.array(["text" if cuts[a]["bottom_ink"] >= 0.01 else "sparse" if cuts[a]["bottom_ink"] > 0 else "blank"
                     for a, _ in joins])
    by_kind = {k: {"share": round(float((kind == k).mean()), 4), "top1": round(float(hit[kind == k].mean()), 4)}
               for k in ("text", "sparse", "blank") if (kind == k).any()}
    s = Settings(method="tsp", time_limit=5.0)

    def solve(strips):
        nodes = np.array([pos[p] for p in strips])
        sub = Compat.from_dense(L[np.ix_(nodes, nodes)], False)
        return [strips[v] for v in order_nodes(sub, s, mixed=False)[0]]

    acc, perfect = [], []
    for k, strips in enumerate(pages.values()):
        if len(strips) >= 2:
            a = order_accuracy(solve(list(np.random.default_rng(k).permutation(strips))), strips)
            acc.append(a)
            perfect.append(a == 1.0)
    succ = {pos[a]: pos[b] for a, b in joins}
    pb = 1 / (1 + np.exp(-L[np.arange(len(L)), best]))
    ok = np.array([succ.get(i) == best[i] for i in range(len(L))])
    claimed = {f">{t}": {"n": int((pb > t).sum()), "share_of_strips": round(float((pb > t).mean()), 4),
                         "actual": round(float(ok[pb > t].mean()), 4)} for t in (0.99, 0.999)}
    return {"pages": len(acc), "strips": len(ids), "strips_per_page": round(len(ids) / len(pages), 1),
            "blank_strips": int(sum(blank.values())), "joins": len(joins), "inked_joins": int(inked.sum()),
            "top1_all": round(float(hit.mean()), 4), "top1_inked": round(float(hit[inked].mean()), 4),
            "single_page_accuracy": round(float(np.mean(acc)), 4),
            "perfect_pages": round(float(np.mean(perfect)), 4), "top1_by_cut": by_kind,
            "claimed_vs_actual": claimed}


def main() -> None:
    if sys.argv[1:] == ["make"]:
        make()
        return
    res = {k: evaluate(ds, npz) for k, (ds, npz) in SETS.items()}
    res["note"] = __doc__
    Path("runs/global_solve/sideways.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "note"}, indent=1))


if __name__ == "__main__":
    main()

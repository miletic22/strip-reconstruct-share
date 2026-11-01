"""Make a smaller dataset from the first N pages of another (pieces are symlinked).

usage: make_subset.py <dataset> <out> --pages 12 [--seed 0]
"""
import argparse
import json
import random
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pages", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    gt = json.loads((a.dataset / "ground_truth.json").read_text())
    man = json.loads((a.dataset / "manifest.json").read_text())
    pages = sorted(gt["pages"])
    random.Random(a.seed).shuffle(pages)
    keep = set(pages[: a.pages])
    pieces = {k: v for k, v in gt["pieces"].items() if v["page_id"] in keep}
    gt_out = dict(gt, pieces=pieces, pages={k: v for k, v in gt["pages"].items() if k in keep},
                  missing=[m for m in gt.get("missing", []) if m.get("page_id") in keep])
    man_out = dict(man, pieces=[p for p in man["pieces"] if p["id"] in pieces])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ground_truth.json").write_text(json.dumps(gt_out))
    (a.out / "manifest.json").write_text(json.dumps(man_out))
    for f in ["generator_params.json", "cuts.json"]:
        if (a.dataset / f).exists():
            (a.out / f).write_text((a.dataset / f).read_text())
    link = a.out / "pieces"
    if not link.exists():
        link.symlink_to((a.dataset / "pieces").resolve())
    print(f"{len(keep)} pages, {len(pieces)} pieces -> {a.out}")

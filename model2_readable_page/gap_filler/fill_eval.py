"""Gap filler accuracy on pages with a known original (simulated dev or real D2 pairs).

Per page: added ink = pixels in the editable zone the filler made dark (< 128) and at
least 40 levels darker than the input; precision = share of added ink with original ink
within 1 px; recall = share of the original's ink lost at the cuts (zone, input light)
that has added ink within 1 px; zone L1 against leaving the gaps blank.
95% CIs by bootstrap over pages.

usage: uv run python model2_readable_page/gap_filler/fill_eval.py --pages data/stage2_fill/d2 --model runs/stage2/fill_v2/fill.pt
"""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from fill_train import ROOT, UNet, fill_page  # noqa: E402
from strip.weights import torch_load  # noqa: E402


def boot(num, den, B=5000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), (B, len(num)))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return num.sum() / max(den.sum(), 1), np.percentile(r, 2.5), np.percentile(r, 97.5)


def evaluate(model, bases, dev):
    P, R, L, Lb = [], [], [], []
    for b in bases:
        img = cv2.imread(b + "_in.png", 0); cov = cv2.imread(b + "_cover.png", 0); tgt = cv2.imread(b + "_target.png", 0)
        filled, zone = fill_page(model, img, cov, dev)
        base = np.where(img == 236, 255, img).astype(int)
        added = zone & (filled.astype(int) < base - 40) & (filled < 128)
        lost = zone & (tgt < 128) & (base >= 170)
        tnear = cv2.dilate((tgt < 128).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        anear = cv2.dilate(added.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        P.append(((added & tnear).sum(), added.sum())); R.append(((lost & anear).sum(), lost.sum()))
        L.append((np.abs(filled.astype(float) - tgt)[zone].sum() / 255, zone.sum()))
        Lb.append((np.abs(base.astype(float) - tgt)[zone].sum() / 255, zone.sum()))
    return {"precision": boot(*zip(*P)), "recall": boot(*zip(*R)), "zone_l1": boot(*zip(*L)),
            "zone_l1_blank": boot(*zip(*Lb)), "pages": len(bases),
            "per_page": {Path(b).name: {"P": [int(x) for x in p], "R": [int(x) for x in r_], "L": [float(x) for x in l],
                                        "Lb": [float(x) for x in lb]} for b, p, r_, l, lb in zip(bases, P, R, L, Lb)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="data/stage2_fill/d2")
    ap.add_argument("--model", default="runs/stage2/fill_v2/fill.pt")
    ap.add_argument("--only", default="", help="comma list of page names to use")
    a = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = UNet(); m.load_state_dict(torch_load(ROOT / a.model)); m.to(dev).eval()
    bases = sorted(f[:-7] for f in glob.glob(str(ROOT / a.pages / "*_in.png")))
    if a.only:
        bases = [b for b in bases if Path(b).name in a.only.split(",")]
    r = evaluate(m, bases, dev)
    f = lambda t: f"{t[0]:.3f} (95% CI {t[1]:.3f}-{t[2]:.3f})"  # noqa: E731
    print(f"{a.model} on {a.pages} ({r['pages']} pages): red ink precision {f(r['precision'])} | lost ink recall "
          f"{f(r['recall'])} | zone L1 {f(r['zone_l1'])} vs blank {f(r['zone_l1_blank'])}")
    print(json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()}))


if __name__ == "__main__":
    main()

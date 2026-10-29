"""Tune the junk rule (strip.junk) on a damaged DEVELOPMENT set simulated from
training-side pages (data/shred_sr_dev_damaged: runs/v2/dev_pdfs, seed 1919,
--damage realistic with --junk-frac 0.04), never on the test set.

tau_chroma: 1.25 x the largest paper chroma of a real dev piece (no real piece
flagged by it on dev). tau_len, tau_conf: over a grid, the pair that flags the
most junk while flagging at most `fpr` of the real dev pieces (the price: a real
piece taken out of the solve loses its joins).

usage: junk_tune.py <compat.npz> <out.json> [--name shred_sr_dev_damaged] [--fpr 0.01]
"""
import argparse
import json

import numpy as np

from strip import junk as J
from strip.contract import GroundTruth, load_manifest
from strip.pieces import load_dataset


def lengths(name, ids):
    ps = load_dataset(f"data/{name}", load_manifest(f"data/{name}"), workers=8)
    ln = {p.id: p.ink.shape[1] for p in ps}
    return np.array([ln[p] for p in ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("compat")
    ap.add_argument("out")
    ap.add_argument("--name", default="shred_sr_dev_damaged")
    ap.add_argument("--fpr", type=float, default=0.01)
    a = ap.parse_args()
    z = np.load(a.compat)
    ids = [str(x) for x in z["ids"]]
    gt = GroundTruth.load(f"data/{a.name}/ground_truth.json")
    sg = np.load(f"runs/global_solve/sig_{a.name}.npz")
    pos = {str(p): k for k, p in enumerate(sg["ids"])}
    o = np.array([pos[p] for p in ids])
    tint = sg["tint"][o]
    is_junk = np.array([gt.pieces[p].page_id.startswith("_junk") for p in ids])
    conf = J.piece_scores(z["L"], bool(z["flips"]))
    ch = J.chroma(tint)
    ln = lengths(a.name, ids)
    tau_chroma = float(1.25 * ch[~is_junk].max())
    best = (-1, None)
    for tl in range(300, 1001, 50):
        for tc in np.arange(-8, 0.01, 0.25):
            f = (ch > tau_chroma) | ((ln < tl) & (conf < tc))
            if f[~is_junk].mean() <= a.fpr:
                r = f[is_junk].mean()
                if r > best[0]:
                    best = (r, (tl, float(tc)))
    tl, tc = best[1]
    rule = {"tau_chroma": tau_chroma, "tau_len": tl, "tau_conf": tc}
    f = J.flag(z["L"], bool(z["flips"]), tint, ln, rule)
    fc = ch > tau_chroma
    kinds = json.load(open(f"data/{a.name}/ground_truth.json"))["damage"]
    by = {}
    for k, p in enumerate(ids):
        if is_junk[k]:
            by.setdefault(kinds.get(p, {}).get("junk", "?"), []).append(bool(f[k]))
    rep = {**rule, "dev": a.name, "compat": a.compat, "fpr_target": a.fpr,
           "junk": int(is_junk.sum()), "real": int((~is_junk).sum()),
           "recall_chroma_only": float(fc[is_junk].mean()), "real_flagged_chroma_only": float(fc[~is_junk].mean()),
           "recall": float(f[is_junk].mean()), "real_flagged": float(f[~is_junk].mean()),
           "recall_by_kind": {k: [len(v), float(np.mean(v))] for k, v in by.items()}}
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

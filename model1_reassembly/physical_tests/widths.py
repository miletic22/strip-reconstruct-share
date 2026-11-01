"""Channel 3: what strip widths say, measured on the real benchmarks and Serbian sets.

    uv run python model1_reassembly/physical_tests/widths.py [--out runs/physical/widths.json]

Per set (measurement with the ground truth; nothing here is tuned):
  thick          strip thickness (px across the strip, piece frame): median, and the sd
                 of interior strips within a page relative to the median (blade pitch
                 plus measurement noise)
  end_strips     thickness of a page's first and last strips relative to the page's
                 interior median, where present (partial strips at the page edges)
  page_sum       for pages with every strip present: sum of thicknesses / strip length
                 (page width over page height); its coefficient of variation across
                 pages against 1 / n (the drop one missing strip causes): the z of a
                 single missing strip
  neighbour      |thickness_i - thickness_j| for true neighbours vs random same-page pairs
                 (a pair term from widths needs this to differ)
"""
import argparse
import json

import numpy as np
from scipy.stats import mannwhitneyu

from common import OUT, ROOT, SETS, feats
from strip.contract import GroundTruth

NAMES = ["s_cdip", "s_isri_ocr", "s_marques", "sr_dev_duplex", "sr_test_4mm", "sr_full_front",
         "shred_sr_test", "shred_sr_test_damaged"]


def measure(name, rng):
    f = feats(name)
    ids = [str(x) for x in f["ids"]]
    pos = {p: k for k, p in enumerate(ids)}
    gt = GroundTruth.load(ROOT / SETS[name][0] / "ground_truth.json")
    th, ln = f["thick"], f["length"]
    rel_sd, firsts, lasts, sums, nb, rnd = [], [], [], [], [], []
    for pg in gt.pages.values():
        sid = pg.strip_ids
        n = len(sid)
        k_in = [k for k, p in enumerate(sid) if p is not None and 0 < k < n - 1]
        if len(k_in) < 4:
            continue
        t_in = np.array([th[pos[sid[k]]] for k in k_in])
        med = np.median(t_in)
        rel_sd.append(t_in.std() / med)
        if sid[0] is not None:
            firsts.append(th[pos[sid[0]]] / med)
        if sid[-1] is not None:
            lasts.append(th[pos[sid[-1]]] / med)
        if all(p is not None for p in sid):
            sums.append((sum(th[pos[p]] for p in sid) / np.median([ln[pos[p]] for p in sid]), n))
        for a, b in zip(sid, sid[1:]):
            if a is not None and b is not None:
                nb.append(abs(th[pos[a]] - th[pos[b]]))
        pr = [p for p in sid if p is not None]
        for _ in range(len(pr)):
            a, b = rng.choice(len(pr), 2, replace=False)
            rnd.append(abs(th[pos[pr[a]]] - th[pos[pr[b]]]))
    out = {"thick_median_px": float(np.median(th)), "interior_sd_rel": float(np.median(rel_sd)),
           "first_rel": np.percentile(firsts, [10, 50, 90]).round(3).tolist() if firsts else None,
           "last_rel": np.percentile(lasts, [10, 50, 90]).round(3).tolist() if lasts else None,
           "n_first": len(firsts), "n_last": len(lasts),
           "neighbour_absdiff_px": float(np.median(nb)), "random_same_page_absdiff_px": float(np.median(rnd)),
           "neighbour_vs_random_p": float(mannwhitneyu(nb, rnd, alternative="less").pvalue)}
    if len(sums) >= 5:
        s = np.array([x for x, _ in sums])
        n = np.median([n for _, n in sums])
        out["page_sum"] = {"pages_complete": len(s), "ratio_median": float(np.median(s)),
                           "cv": float(s.std() / s.mean()), "one_missing_drop": float(1 / n),
                           "z_one_missing": float((1 / n) / (s.std() / s.mean()))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "widths.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for name in NAMES:
        res[name] = measure(name, rng)
        print(name, json.dumps(res[name]), flush=True)
    open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

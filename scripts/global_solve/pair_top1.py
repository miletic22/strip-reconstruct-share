"""Row-level top-1 of the true successor (before any solver), split by damage.

For every true pair (a, b) of a damaged set, the upright view of a is node
2k + flipped(a); top-1 = b's upright view is the best successor in that row
(own views excluded). Also counts torn fragments that are not anchors: their
true neighbours are the adjacent strips overlapping in y (segments), so a
fragment is a hit if its best successor (either orientation) is a piece of the
next strip of the same page overlapping it.

usage: pair_top1.py <dataset_dir> <compat.npz> [...]
"""
import json
import sys
from collections import Counter

import numpy as np

from strip.contract import GroundTruth
from strip.evaluate import true_pairs
from strip.evaluate_damage import base_page, load_damage


def main():
    ds = sys.argv[1]
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    dmg = load_damage(ds)
    for path in sys.argv[2:]:
        z = np.load(path)
        ids = [str(x) for x in z["ids"]]
        pos = {p: k for k, p in enumerate(ids)}
        L = np.array(z["L"], np.float64)
        flips = bool(z["flips"])
        m = len(L)
        np.fill_diagonal(L, -np.inf)
        if flips:
            k = np.arange(m)
            L[k, k ^ 1] = -np.inf
        best = L.argmax(1)

        def up(p):
            return 2 * pos[p] + int(gt.pieces[p].flipped) if flips else pos[p]

        tot, hit = Counter(), Counter()
        for (a, b), kind in true_pairs(gt).items():
            if a not in pos or b not in pos:
                continue
            types = set(dmg["damage"].get(a, {})) | set(dmg["damage"].get(b, {}))
            if kind == "gap":
                types.add("missing")
            h = best[up(a)] == up(b)
            for t in (types or {"clean"}) | {"all"}:
                tot[t] += 1
                hit[t] += h
        # non-anchor fragments
        ext = {}
        for anchor, s in dmg["segments"].items():
            for f in s["fragments"]:
                ext[f["piece_id"]] = (base_page(s["page_id"]), s["strip_index"], f["y0_px"], f["y1_px"],
                                      f["piece_id"] == anchor)
        for p, t in gt.pieces.items():
            if p not in ext and not t.page_id.startswith("_junk") and "#" not in t.page_id:
                ext[p] = (base_page(t.page_id), t.strip_index, 0, 1e9, True)
        fh, fn = 0, 0
        for p, (pg, si, y0, y1, anc) in ext.items():
            if anc or p not in pos:
                continue
            fn += 1
            v = up(p)
            q = ids[best[v] // 2] if flips else ids[best[v]]
            e = ext.get(q)
            fh += bool(e and e[0] == pg and e[1] == si + 1 and min(y1, e[3]) > max(y0, e[2]))
        res = {t: (tot[t], round(hit[t] / tot[t], 4)) for t in sorted(tot)}
        res["fragment_next_strip"] = (fn, round(fh / max(fn, 1), 4))
        print(path, json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

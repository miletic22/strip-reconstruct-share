"""Per cut type: rank of the true lower neighbour among all candidates, per single feature.
Ties count half, so an uninformative feature lands at the middle rank."""
import sys
import numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.features import NAMES, join_labels, make_views, pair_features, same_piece
from strip.pieces import load_dataset

HIGHER_IS_BETTER = {"ncc", "ncc_words"}

if __name__ == "__main__":
    ds = sys.argv[1]
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    views = make_views(load_dataset(ds, load_manifest(ds), 12))
    F = pair_features(views); y = join_labels(views, gt); n = len(views)
    invalid = same_piece(n)
    kinds = {}
    for i, j in zip(*np.nonzero(y)):
        a, b = gt.pieces[views[i].id], gt.pieces[views[j].id]
        upper = a if a.strip_index < b.strip_index else b
        lower = b if upper is a else a
        kind = "gap" if lower.strip_index - upper.strip_index > 1 else upper.bottom_edge
        kinds.setdefault(kind, []).append((i, j))
    print(f"{n} views; median rank of the true partner (0 = best, {n // 2} = chance)")
    print(f"{'feature':<12}" + "".join(f"{k:>15}" for k in sorted(kinds)))
    for f, name in enumerate(NAMES):
        if name in ("ink_i", "ink_j", "rough_i", "words_i", "pitch_k", "shift"):
            continue
        sign = -1 if name in HIGHER_IS_BETTER else 1
        out = f"{name:<12}"
        for kind in sorted(kinds):
            ranks = []
            for i, j in kinds[kind]:
                row = sign * F[i, :, f]
                ok = ~invalid[i] & np.isfinite(row)
                if not np.isfinite(row[j]):
                    continue
                ranks.append((row[ok] < row[j]).sum() + 0.5 * ((row[ok] == row[j]).sum() - 1))
            out += f"{np.median(ranks) if ranks else float('nan'):>15.0f}"
        print(out)
    print("pairs per kind:", {k: len(v) for k, v in sorted(kinds.items())})

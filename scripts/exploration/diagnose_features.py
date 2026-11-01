"""For true joins: where does the true partner rank on each feature, by cut type?"""
import sys
import numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.features import NAMES, join_labels, make_views, pair_features, same_piece
from strip.pieces import load_dataset

if __name__ == "__main__":
    ds = sys.argv[1]
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    views = make_views(load_dataset(ds, load_manifest(ds), 12))
    F = pair_features(views); y = join_labels(views, gt); n = len(views)
    F[same_piece(n)] = np.nan
    kinds = {}
    for i, j in zip(*np.nonzero(y)):
        a, b = gt.pieces[views[i].id], gt.pieces[views[j].id]
        upper = a if a.strip_index < b.strip_index else b
        kinds.setdefault(upper.bottom_edge, []).append((i, j))
    for f, name in enumerate(NAMES):
        line = f"{name:<12}"
        for kind, pairs in sorted(kinds.items()):
            vals = np.array([F[i, j, f] for i, j in pairs])
            neg = F[..., f][~y.astype(bool) & ~same_piece(n)]
            line += f" | {kind[:6]} true med {np.nanmedian(vals):7.3f}"
        line += f" | neg med {np.nanmedian(neg):7.3f}"
        print(line)
    # rank of true j among all j for row i by ncc, text cuts
    for kind, pairs in sorted(kinds.items()):
        ranks = [int((F[i, :, 0] > F[i, j, 0]).sum()) for i, j in pairs]
        print(kind, "ncc rank of true partner: median", np.median(ranks), "top1", np.mean(np.array(ranks) == 0))

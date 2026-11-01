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
    F[same_piece(n)] = -9
    c = {k: NAMES.index(k) for k in NAMES}
    rows = []
    for i, j in zip(*np.nonzero(y)):
        a = gt.pieces[views[i].id]; b = gt.pieces[views[j].id]
        upper = a if a.strip_index < b.strip_index else b
        if upper.bottom_edge != "text" or abs(a.strip_index - b.strip_index) > 1: continue
        rank = int((F[i, :, c["ncc"]] > F[i, j, c["ncc"]]).sum())
        best = int(np.argmax(F[i, :, c["ncc"]]))
        rows.append((F[i, j, c["ink_i"]], F[i, j, c["ink_j"]], F[i, j, c["ncc"]], F[i, j, c["shift"]], rank, F[i, best, c["ncc"]], views[best].id == views[j].id))
    rows.sort(key=lambda r: r[4])
    print("ink_i  ink_j  ncc   shift rank best_ncc")
    for r in rows[::6]:
        print(f"{r[0]:.3f}  {r[1]:.3f}  {r[2]:.2f}  {r[3]:.0f}  {r[4]:>4}  {r[5]:.2f}")
    r = np.array([x[:6] for x in rows])
    both = (r[:, 0] > 0.005) & (r[:, 1] > 0.005)
    print("both sides inked:", both.mean(), " top1 among those:", (r[both, 4] == 0).mean(), " top1 among one-sided:", (r[~both, 4] == 0).mean())

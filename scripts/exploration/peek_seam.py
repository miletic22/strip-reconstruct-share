"""Stitch true text-cut pairs at the seam: a's bottom 30 rows over b's top 30 rows, plus ink bands."""
import sys
import cv2, numpy as np
from strip.contract import GroundTruth, load_manifest
from strip.features import make_views, _band_profile
from strip.pieces import load_dataset

if __name__ == "__main__":
    ds = sys.argv[1]
    gt = GroundTruth.load(f"{ds}/ground_truth.json")
    ps = {p.id: p for p in load_dataset(ds, load_manifest(ds), 12)}
    from strip.pieces import rotated
    up = lambda pid: ps[pid] if not gt.pieces[pid].flipped else rotated(ps[pid])
    rows = []
    for page in list(gt.pages.values())[:6]:
        ids = page.strip_ids
        for a, b in zip(ids, ids[1:]):
            if a and b and gt.pieces[a].bottom_edge == "text":
                A, B = up(a), up(b)
                ya, yb = int(np.median(A.bottom)), int(np.median(B.top))
                seam = np.vstack([A.rgb[ya - 30:ya, :1000], np.full((3, 1000, 3), (255, 0, 0)), B.rgb[yb:yb + 30, :1000]])
                pa, pb = _band_profile(A, "bottom", 2000)[:1000], _band_profile(B, "top", 2000)[:1000]
                bars = np.vstack([np.repeat(255 - 255 * pa[None, :], 8, 0), np.repeat(255 - 255 * pb[None, :], 8, 0)])
                rows += [seam.astype(np.uint8), cv2.cvtColor(bars.astype(np.uint8), cv2.COLOR_GRAY2RGB), np.full((12, 1000, 3), 128, np.uint8)]
                if len(rows) >= 12: break
        if len(rows) >= 12: break
    cv2.imwrite("runs/peek_seam.png", np.vstack(rows)[..., ::-1])

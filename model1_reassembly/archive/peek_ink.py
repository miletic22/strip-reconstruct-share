"""Save original | ink map for a few pieces, to eyeball extraction."""
import json
import sys

import cv2
import numpy as np

from strip.pieces import extract

ds, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6
gt = json.load(open(f"{ds}/ground_truth.json"))
rows = []
for pid, t in list(gt["pieces"].items())[:n]:
    img = cv2.imread(f"{ds}/pieces/{pid}.jpg")[..., ::-1]
    p = extract(img, pid)
    ink = (255 - p.ink * 255).astype(np.uint8)
    ink = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)
    for ln in p.lines:
        cv2.line(ink, (0, ln.core_top), (40, ln.core_top), (0, 0, 255), 1)
        cv2.line(ink, (0, ln.core_bottom), (40, ln.core_bottom), (255, 0, 0), 1)
    up = p.rgb[..., ::-1].astype(np.uint8)
    cv2.putText(up, f"truth_flip={t['flipped']} pred={p.flipped} score={p.orient_score:.3f} lines={len(p.lines)}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    rows += [up, ink, np.full((10, up.shape[1], 3), 128, np.uint8)]
w = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite("runs/peek_ink.jpg", cv2.resize(np.vstack(rows), None, fx=0.5, fy=0.5))

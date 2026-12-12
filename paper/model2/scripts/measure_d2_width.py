"""Measure the paper width of D2's real shredded strips from the release's masks.

For every strip of D2 (Paixao et al., S-ISRI-OCR), the mask marks paper pixels.
A strip's width is the median, over rows that contain paper, of the number of
paper pixels in the row. Reports the median and 10th/90th percentiles over all
strips, in pixels and in mm at 300 dpi (the scan resolution of the release;
the JPEG files carry no dpi tag). Reads the third-party data in place; copies
no image. Writes generated/d2_strip_width.json.

    uv run --with numpy python scripts/measure_d2_width.py [D2_DIR]

D2_DIR may also be given as an environment variable; see below for the default.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repository root (paper/model2 -> root)
# D2 is third-party data and is not in git. Pass its folder as the first argument or set D2_DIR;
# the default is data/external/ufes_paixao/raw/datasets/D2 under the repository root.
D2 = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("D2_DIR")
      or os.path.join(ROOT, "data", "external", "ufes_paixao", "raw", "datasets", "D2"))
if not glob.glob(os.path.join(D2, "mechanical", "D*", "masks", "*.npy")):
    sys.exit(f"D2 masks not found under {D2}/mechanical/D*/masks/*.npy.\n"
             "Download the D2 release of Paixao et al. (not redistributed here) and pass its folder:\n"
             "    python scripts/measure_d2_width.py /path/to/D2   (or set D2_DIR)\n"
             "The committed result is generated/d2_strip_width.json.")
DPI = 300
MM = 25.4 / DPI

widths, per_doc = [], {}
for doc in sorted(glob.glob(os.path.join(D2, "mechanical", "D*"))):
    w = []
    for m in sorted(glob.glob(os.path.join(doc, "masks", "*.npy"))):
        rows = np.load(m).astype(bool).sum(1)
        rows = rows[rows > 0]
        if len(rows):
            w.append(float(np.median(rows)))
    per_doc[os.path.basename(doc)] = {"strips": len(w), "median_px": float(np.median(w))}
    widths += w

a = np.array(widths)
p10, p50, p90 = np.percentile(a, [10, 50, 90])
out = {
    "source": "D2 masks, data/external/ufes_paixao/raw/datasets/D2/mechanical/*/masks/*.npy",
    "method": "per strip: median over paper rows of paper pixels per row; then over strips",
    "dpi_assumed": DPI,
    "documents": len(per_doc),
    "strips": int(a.size),
    "median_px": float(p50), "p10_px": float(p10), "p90_px": float(p90),
    "median_mm": round(p50 * MM, 2), "p10_mm": round(p10 * MM, 2), "p90_mm": round(p90 * MM, 2),
    "per_document": per_doc,
}
os.makedirs(os.path.join(HERE, "generated"), exist_ok=True)
with open(os.path.join(HERE, "generated", "d2_strip_width.json"), "w") as f:
    json.dump(out, f, indent=1)
print({k: v for k, v in out.items() if k != "per_document"})

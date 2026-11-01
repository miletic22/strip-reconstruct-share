"""Cut kinds (text / sparse / blank) for the real benchmarks, which have no cuts.json:
the share of columns along the cut where either side shows ink within 3 rows of the
edge (pieces.Piece.edge_band, skipping the 2 blurred rows at the edge), with the
simulator's thresholds (shredder.cut_kind: >= 0.01 text, > 0 sparse, else blank).
An approximation from the scans; evaluator-only, like cuts.json.

    uv run python model1_reassembly/physical_tests/real_cut_kinds.py s_cdip s_isri_ocr s_marques
"""
import json
import sys

import numpy as np

from common import OUT, ROOT, SETS
from strip.contract import GroundTruth, load_manifest
from strip.evaluate import true_pairs
from strip.pieces import load_dataset
from strip.shredder import cut_kind

if __name__ == "__main__":
    for name in sys.argv[1:]:
        ds = ROOT / SETS[name][0]
        pieces = {p.id: p for p in load_dataset(ds, load_manifest(ds), workers=10)}
        gt = GroundTruth.load(ds / "ground_truth.json")
        out = {}
        for (a, b), kind in true_pairs(gt).items():
            ea = pieces[a].edge_band("bottom", 3, 2).max(0)
            eb = pieces[b].edge_band("top", 3, 2).max(0)
            n = min(len(ea), len(eb))
            ink = float(((ea[:n] > 0.5) | (eb[:n] > 0.5)).mean())
            out[a] = {"bottom_ink": ink, "kind": cut_kind(ink)}
        (OUT / f"cutkinds_{name}.json").write_text(json.dumps(out))
        from collections import Counter
        print(name, Counter(v["kind"] for v in out.values()))

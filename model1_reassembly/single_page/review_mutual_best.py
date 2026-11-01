"""Review check: how clean would self-training pseudo-labels be on the real pile?

For each benchmark and the existing compatibility matrices (runs/global_solve/
compat_hand_<ds>.npz; deep matrices when present under runs/compat/), take the
mutual-best pairs (j = argmax of row i and i = argmax of column j), optionally
with a margin over the runner-up, and report their precision (true adjacent
pair) and coverage (share of true pairs recovered). Pseudo-labels for
test-time self-training are only useful if precision is high at useful coverage.
Output: runs/review/mutual_best.json

    uv run python model1_reassembly/single_page/review_mutual_best.py
"""
import json
from pathlib import Path

import numpy as np

from strip.contract import GroundTruth
from strip.evaluate import true_pairs

ROOT = Path(__file__).resolve().parents[2]


def main():
    res = {}
    for ds in ("s_marques", "s_isri_ocr", "s_cdip"):
        for f in (ROOT / f"runs/global_solve/compat_hand_{ds}.npz", ROOT / f"runs/compat/{ds}.npz"):
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            ids, L = [str(x) for x in z["ids"]], z["L"].astype(np.float64)
            np.fill_diagonal(L, -np.inf)
            gt = GroundTruth.load(ROOT / f"data/{ds}/ground_truth.json")
            pairs = set(true_pairs(gt))
            pos = {p: k for k, p in enumerate(ids)}
            n = len(ids)
            best_j = L.argmax(1)
            best_i = L.argmax(0)
            srt_r = np.sort(L, 1)
            srt_c = np.sort(L, 0)
            row_margin = srt_r[:, -1] - srt_r[:, -2]
            col_margin = srt_c[-1, :] - srt_c[-2, :]
            out = {}
            for thr in (0.0, 0.5, 1.0, 2.0):
                sel = [(i, int(best_j[i])) for i in range(n)
                       if best_i[best_j[i]] == i and min(row_margin[i], col_margin[best_j[i]]) >= thr]
                hit = sum((ids[i], ids[j]) in pairs for i, j in sel)
                out[f"margin>={thr}"] = {"n": len(sel), "precision": round(hit / max(len(sel), 1), 3),
                                         "coverage": round(hit / len(pairs), 3)}
            top1 = float(np.mean([best_j[pos[a]] == pos[b] for a, b in pairs]))
            res[f"{ds}/{f.parent.name}"] = {"source": str(f.relative_to(ROOT)), "top1_all": round(top1, 3), **out}
            print(ds, f.parent.name, "top1", round(top1, 3), json.dumps(out), flush=True)
    (ROOT / "runs/review/mutual_best.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

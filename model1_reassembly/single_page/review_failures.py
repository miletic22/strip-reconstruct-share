"""Review check: where does the edge compatibility fail on the REAL strips?

For D1-D3 and the hand-crafted compatibility matrices in runs/global_solve
(compat_hand_<ds>.npz, log-odds L[i, j] that j follows i), every true adjacent
pair (i, j) is ranked in row i. Each pair is tagged with cheap physical
properties computed from the piece images:
  gap        a blank strip between them was dropped (benchmark protocol)
  edge_ink   ink share in the 8 px band inside i's bottom and j's top edges
  width_mm   strip widths (piece height at 300 dpi; pieces are rotated 90 deg)
Then top-1 accuracy is broken down by these tags (an error taxonomy), and the
worst failures (true successor ranked far down, with text at the cut) are
rendered: i above the true j, and i above the impostor that won.
Outputs runs/review/failures_<ds>.json and runs/review/fail_<ds>_<k>.png.

    uv run python model1_reassembly/single_page/review_failures.py s_isri_ocr s_cdip s_marques
    uv run python model1_reassembly/single_page/review_failures.py s_isri_ocr=runs/compat/s_isri_ocr.npz   (deep matrix)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from strip.contract import GroundTruth
from strip.evaluate import true_pairs

ROOT = Path(__file__).resolve().parents[2]
BAND = 8


def load_piece(ds, pid):
    img = cv2.imread(str(ROOT / f"data/{ds}/pieces/{pid}.jpg"))
    b, g, r = [img[..., k].astype(np.int32) for k in range(3)]
    backing = (b - r > 40)
    gray = img.mean(2)
    paper = ~backing
    ink = paper & (gray < 140)
    return img, paper, ink


def edge_ink(paper, ink, side):
    cols = np.where(paper.any(0))[0]
    vals = []
    for c in cols[:: 4]:
        rows = np.where(paper[:, c])[0]
        if len(rows) < 2 * BAND:
            continue
        sl = slice(rows[0], rows[0] + BAND) if side == "top" else slice(rows[-1] - BAND + 1, rows[-1] + 1)
        vals.append(ink[sl, c].mean())
    return float(np.mean(vals)) if vals else 0.0


def crop_edge(img, paper, side, rows=30):
    """Unroll the edge: per column, `rows` px inward from the paper edge (the cut
    becomes a straight line; bowing and tilt are removed)."""
    cols = np.where(paper.sum(0) > rows + 4)[0]
    out = np.full((rows, len(cols), 3), 255, np.uint8)
    for n, c in enumerate(cols):
        r = np.where(paper[:, c])[0]
        if side == "bottom":
            seg = img[r[-1] - rows + 1:r[-1] + 1, c]
        else:
            seg = img[r[0]:r[0] + rows, c]
        out[:len(seg), n] = seg
    return out


def render(ds, i, j, k, out):
    a, pa, _ = load_piece(ds, i)
    tj, pj, _ = load_piece(ds, j)
    tk, pk, _ = load_piece(ds, k)
    A = crop_edge(a, pa, "bottom")
    J = crop_edge(tj, pj, "top")
    K = crop_edge(tk, pk, "top")
    w = min(A.shape[1], J.shape[1], K.shape[1], 1400)
    sep = np.full((4, w, 3), (0, 0, 255), np.uint8)
    left = np.vstack([A[:, :w], sep, J[:, :w]])
    right = np.vstack([A[:, :w], sep, K[:, :w]])
    gap = np.full((left.shape[0], 20, 3), 255, np.uint8)
    canvas = np.hstack([left, gap, right])
    cv2.putText(canvas, "TRUE", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 160, 0), 1)
    cv2.putText(canvas, "CHOSEN (impostor)", (w + 25, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    cv2.imwrite(str(out), canvas)


def main(dsets):
    for arg in dsets:
        ds, _, cpath = arg.partition("=")
        tag = "deep_" if cpath else ""
        z = np.load(ROOT / (cpath or f"runs/global_solve/compat_hand_{ds}.npz"), allow_pickle=True)
        ids, L = [str(x) for x in z["ids"]], z["L"].astype(np.float64)
        np.fill_diagonal(L, -np.inf)
        pos = {p: k for k, p in enumerate(ids)}
        gt = GroundTruth.load(ROOT / f"data/{ds}/ground_truth.json")
        pairs = true_pairs(gt)
        cache = {}

        def props(pid):
            if pid not in cache:
                img, paper, ink = load_piece(ds, pid)
                h = int(np.median(paper.sum(0)[paper.sum(0) > 0]))
                cache[pid] = dict(top=edge_ink(paper, ink, "top"), bottom=edge_ink(paper, ink, "bottom"),
                                  width_mm=h / 300 * 25.4)
            return cache[pid]

        recs = []
        for (a, b), kind in pairs.items():
            i, j = pos[a], pos[b]
            row = L[i]
            same_page = [pos[p] for p in ids if gt.pieces[p].page_id == gt.pieces[a].page_id and p != a]
            rank_all = int((row > row[j]).sum()) + 1
            rank_page = int((row[same_page] > row[j]).sum()) + 1
            k = int(np.argmax(row))
            pa, pb = props(a), props(b)
            recs.append(dict(a=a, b=b, gap=kind == "gap", rank_all=rank_all, rank_page=rank_page,
                             margin=float(row[k] - row[j]), impostor=ids[k],
                             impostor_same_page=gt.pieces[ids[k]].page_id == gt.pieces[a].page_id,
                             edge_ink=min(pa["bottom"], pb["top"]), width_a=pa["width_mm"]))
        ei = np.array([r["edge_ink"] for r in recs])
        q = np.quantile(ei, [1 / 3, 2 / 3])

        def acc(sel, key="rank_page"):
            s = [r for r in recs if sel(r)]
            return {"n": len(s), "top1": round(float(np.mean([r[key] == 1 for r in s])), 3) if s else None}

        widths = [v["width_mm"] for v in cache.values()]
        summary = {
            "dataset": ds, "n_pairs": len(recs),
            "strip_width_mm": {"median": round(float(np.median(widths)), 2),
                               "p10": round(float(np.percentile(widths, 10)), 2),
                               "p90": round(float(np.percentile(widths, 90)), 2)},
            "top1_same_page": acc(lambda r: True), "top1_all_strips": acc(lambda r: True, "rank_all"),
            "by_gap": {"gap": acc(lambda r: r["gap"]), "adjacent": acc(lambda r: not r["gap"])},
            "by_edge_ink_tercile": {"low": acc(lambda r: r["edge_ink"] <= q[0]),
                                    "mid": acc(lambda r: q[0] < r["edge_ink"] <= q[1]),
                                    "high": acc(lambda r: r["edge_ink"] > q[1])},
            "edge_ink_terciles": [round(float(x), 4) for x in q],
            "errors_impostor_same_page_share": round(float(np.mean(
                [r["impostor_same_page"] for r in recs if r["rank_all"] > 1])), 3),
        }
        worst = sorted([r for r in recs if (cpath or r["edge_ink"] > q[1]) and not r["gap"]], key=lambda r: -r["margin"])[:6]
        for n, r in enumerate(worst):
            render(ds, r["a"], r["b"], r["impostor"], ROOT / f"runs/review/fail_{tag}{ds}_{n}.png")
        summary["worst_rendered"] = worst
        (ROOT / f"runs/review/failures_{tag}{ds}.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k != "worst_rendered"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["s_isri_ocr"])

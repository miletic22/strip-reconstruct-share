"""Export a real run for the scroll demo.

usage: export_demo.py <dataset> <pdf_dir> <model.joblib> <out_dir> [--example-kind between_lines]

Everything the demo shows comes from this run: the intact pages (rendered from
the source PDFs), the true cut positions, the raw piece scans the solver read,
the upright strips it extracted, one strip's actual candidate scores and LM
evidence, the solution with per-join confidence, and the measured metrics. The
ground truth is used only to colour joins right/wrong and to draw the pages.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from strip.contract import GroundTruth, load_manifest
from strip.evaluate import evaluate, true_pairs
from strip.lm import LineScorer
from strip.pipeline import prepare, solve
from strip.rerank import NAMES2, text_pair
from strip.features import NAMES
from strip.weights import joblib_load

W = 640  # demo image width in px


def save(img_rgb: np.ndarray, path: Path, width: int = W, quality: int = 80) -> tuple[int, int]:
    h, w = img_rgb.shape[:2]
    scale = width / w
    out = cv2.resize(img_rgb.astype(np.uint8), (width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return out.shape[1], out.shape[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--example-kind", default="between_lines")
    args = ap.parse_args()
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    gt = GroundTruth.load(args.dataset / "ground_truth.json")
    manifest = load_manifest(args.dataset)
    bundle = joblib_load(args.model)
    scorer = LineScorer()
    prep = prepare(args.dataset, 12, False, scorer)
    trace = {}
    sol_nolm = solve(prep, bundle, None, args.threshold)
    m_nolm = evaluate(gt, sol_nolm)
    sol = solve(prep, bundle, scorer, args.threshold, trace)
    metrics = evaluate(gt, sol)
    views = prep.views
    vid = {(v.id, v.flipped): k for k, v in enumerate(views)}

    # Pages: rendered from the source PDFs, with true cut positions
    pages = []
    for page in sorted(gt.pages.values(), key=lambda p: p.page_id):
        pdf = args.pdf_dir / f"{page.doc_id}.pdf"
        k = int(page.page_id.rsplit("/p", 1)[1])
        with pymupdf.open(pdf) as doc:
            pix = doc[k].get_pixmap(dpi=int(round(72 * W / doc[k].rect.width)), alpha=False)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        name = f"pages/{len(pages):03d}.jpg"
        w, h = save(img, out / name)
        scale = h / page.height_px
        strips = []
        for sid in page.strip_ids:
            if sid is None:
                strips.append(None)
                continue
            t = gt.pieces[sid]
            strips.append({"id": sid, "y0": round(t.y_top * scale, 1), "y1": round(t.y_bottom * scale, 1)})
        pages.append({"id": page.page_id, "doc": page.doc_id, "img": name, "w": w, "h": h, "strips": strips})

    # Raw scans as the solver received them, and the upright strips it extracted
    chosen = {pid: (pid in set(sol.flipped)) for pid in gt.pieces}
    pieces = {}
    for p in manifest["pieces"]:
        pid = p["id"]
        scan = cv2.imread(str(args.dataset / p["file"]))[..., ::-1]
        sw, sh = save(scan, out / f"scans/{pid}.jpg", width=W // 2, quality=70)
        v = views[vid[(pid, chosen[pid])]]
        uw, uh = save(v.rgb, out / f"strips/{pid}.jpg")
        s = uw / v.width
        pieces[pid] = {"scan": [sw, sh], "strip": [uw, uh],
                       "top": round(float(np.median(v.top)) * s, 1),
                       "bottom": round(float(np.median(v.bottom)) * s, 1),
                       "flipped_by_solver": chosen[pid], "truly_flipped": gt.pieces[pid].flipped}

    # One strip's real evidence: its top candidates below, stage 1 vs stage 2, LM lines
    pairs = true_pairs(gt)
    cand, X2, p2, P1 = trace["cand"], trace["X2"], trace["p2"], trace["P1"]
    F = prep.feat
    example = None
    for (a, b), kind in pairs.items():
        if kind != args.example_kind:
            continue
        i, j = vid[(a, gt.pieces[a].flipped)], vid[(b, gt.pieces[b].flipped)]
        rows = np.flatnonzero(cand[:, 0] == i)
        if not len(rows) or j not in cand[rows, 1]:
            continue
        kj = rows[cand[rows, 1] == j][0]
        if not X2[kj, NAMES2.index("lm_has")]:
            continue
        r1 = int(X2[kj, NAMES2.index("rank_row")])
        r2 = int((p2[rows] > p2[kj]).sum())
        if r1 > 0 and r2 == 0:           # the LM stage moved the true partner to first place
            example = (i, j, rows)
            break
    if example is None:
        print("no example where stage 2 promoted the true partner; taking the first LM-scored true join")
        for (a, b), kind in pairs.items():
            i, j = vid[(a, gt.pieces[a].flipped)], vid[(b, gt.pieces[b].flipped)]
            rows = np.flatnonzero(cand[:, 0] == i)
            if len(rows) and j in cand[rows, 1] and X2[rows[cand[rows, 1] == j][0], NAMES2.index("lm_has")]:
                example = (i, j, rows)
                break
    ex = None
    if example:
        i, j, rows = example
        fe = F.block(np.array([i]))[0]
        order = rows[np.argsort(-P1[i, cand[rows, 1]])][:6]
        cands = []
        for k in order:
            jj = int(cand[k, 1])
            tp = text_pair(views, prep.texts, i, jj)
            cands.append({
                "id": views[jj].id, "true": bool(jj == j),
                "p1": round(float(P1[i, jj]), 4), "p2": round(float(p2[k]), 4),
                "ncc": round(float(fe[jj, NAMES.index("ncc")]), 3),
                "ncc_words": round(float(fe[jj, NAMES.index("ncc_words")]), 3),
                "pitch_resid": None if np.isnan(fe[jj, NAMES.index("pitch_resid")]) else round(float(fe[jj, NAMES.index("pitch_resid")]), 3),
                "lm_pmi": None if np.isnan(X2[k, NAMES2.index("lm_pmi")]) else round(float(X2[k, NAMES2.index("lm_pmi")]), 2),
                "upper_line": tp[0] if tp else None, "lower_line": tp[1] if tp else None,
            })
        ex = {"anchor": views[i].id, "kind": pairs.get((views[i].id, views[j].id), "?"), "candidates": cands,
              "n_candidates_total": int(len(cand)), "n_pairs_total": int(len(views) * (len(views) - 2))}

    joins = [{"a": a, "b": b, "p": round(float(p), 3), "correct": (a, b) in pairs} for a, b, p in sol.joins]
    data = {
        "dataset": args.dataset.name, "n_pieces": len(manifest["pieces"]), "n_pages": len(pages),
        "pages": pages, "pieces": pieces, "chains": sol.chains, "joins": joins,
        "example": ex,
        "metrics": {"with_lm": metrics, "without_lm": m_nolm},
        "model": {"lm": "Qwen/Qwen3-0.6B-Base (local, fp16 on Apple GPU)", "ocr": "Tesseract 5 (srp, srp_latn, eng)",
                  "trained_on": bundle.get("trained_on", [])},
    }
    (out / "run.json").write_text(json.dumps(data, ensure_ascii=False))
    print(f"exported {len(pages)} pages, {len(pieces)} pieces to {out}; "
          f"neighbour accuracy {metrics['neighbor_accuracy']:.3f} (no LM {m_nolm['neighbor_accuracy']:.3f})")


if __name__ == "__main__":
    main()

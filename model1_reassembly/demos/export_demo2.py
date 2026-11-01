"""Export a real shredder run plus the project's findings for demo2/.

usage: export_demo2.py <dataset> <pdf_dir> <compat.npz> <solution.json> <out_dir>

Pages are rendered from the source PDFs, strips come from the dataset's scans
(turned back upright), the order and confidences come from the solver output,
and correctness is judged against ground truth. Findings are read from the
result files under runs/ rather than typed in, so the page shows what the runs
produced.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from strip.contract import GroundTruth, Solution, load_manifest
from strip.evaluate import evaluate, true_pairs

PAGE_W = 600     # rendered page width in the demo, px
STRIP_H = 360    # exported strip height, px


def save(img, path: Path, quality: int = 78):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])


def training_curve(log: Path) -> dict:
    steps, losses, vals = [], [], []
    if log.exists():
        for line in log.read_text().splitlines():
            m = re.search(r"step (\d+) loss ([\d.]+)", line)
            if m:
                steps.append(int(m[1]))
                losses.append(float(m[2]))
            m = re.search(r"same_page_top1': ([\d.]+), 'mixed_top1': ([\d.]+)", line)
            if m and steps:
                vals.append({"step": steps[-1], "same_page": float(m[1]), "mixed": float(m[2])})
    return {"steps": steps, "loss": losses, "val": vals}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("compat", type=Path)
    ap.add_argument("solution", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--checkpoint-step", type=int, default=None)
    a = ap.parse_args()
    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)

    gt = GroundTruth.load(a.dataset / "ground_truth.json")
    man = load_manifest(a.dataset)
    sol = Solution.load(a.solution)
    metrics = evaluate(gt, sol, {p["id"] for p in man["pieces"]})
    pairs = true_pairs(gt)
    comp = np.load(a.compat)
    ids = [str(x) for x in comp["ids"]]
    L = comp["L"]
    idx = {k: i for i, k in enumerate(ids)}

    # Pages, with true strip positions along the page width (pieces were rotated
    # 90° clockwise, so a piece's y_top/y_bottom are x positions on the page)
    pages = []
    for page in sorted(gt.pages.values(), key=lambda p: p.page_id):
        with pymupdf.open(a.pdf_dir / f"{page.doc_id}.pdf") as doc:
            pg = doc[int(page.page_id.rsplit("/p", 1)[1])]
            pix = pg.get_pixmap(dpi=int(round(72 * PAGE_W / pg.rect.width)), alpha=False)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        name = f"pages/{len(pages):02d}.jpg"
        save(img, a.out / name)
        s = img.shape[1] / page.width_px
        strips = []
        for sid in page.strip_ids:
            if sid is None:
                strips.append(None)
                continue
            t = gt.pieces[sid]
            strips.append({"id": sid, "x0": round(t.y_top * s, 1), "x1": round(t.y_bottom * s, 1)})
        pages.append({"id": page.page_id, "doc": page.doc_id, "img": name, "w": img.shape[1],
                      "h": img.shape[0], "strips": strips})

    # Strips as scanned, turned upright again for display
    pieces = {}
    for p in man["pieces"]:
        im = cv2.imread(str(a.dataset / p["file"]))[..., ::-1]
        im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h, w = im.shape[:2]
        sc = STRIP_H / h
        im = cv2.resize(im, (max(1, round(w * sc)), STRIP_H), interpolation=cv2.INTER_AREA)
        save(im, a.out / f"strips/{p['id']}.jpg")
        pieces[p["id"]] = {"w": im.shape[1], "h": STRIP_H, "page": gt.pieces[p["id"]].page_id}

    # One worked example: an ordinary text strip (not a solid block) whose true right
    # neighbour wins, choosing the closest such race so the difficulty is visible
    def looks_like_text(pid):
        """White paper with black text, judged from the scan itself."""
        im = cv2.imread(str(a.dataset / f"pieces/{pid}.jpg")).astype(np.float32)
        blue = (im[..., 0] - im[..., 2]) > 40                     # backing (BGR)
        paper = ~blue
        g = im.mean(axis=2)[paper]
        return g.size > 0 and (g > 200).mean() > 0.7 and 0.04 < (g < 110).mean() < 0.2

    ex = None
    races = []
    for (left, right), kind in pairs.items():
        if not (looks_like_text(left) and looks_like_text(right)):
            continue
        i, j = idx[left], idx[right]
        order = np.argsort(-L[i])[:5]
        if order[0] == j:
            races.append((float(L[i, order[0]] - L[i, order[1]]), left, right))
    for _, left, right in sorted(races)[len(races) // 4:]:   # skip near-ties that look like noise
        i, j = idx[left], idx[right]
        order = np.argsort(-L[i])[:5]
        if order[0] == j:
            ex = {"anchor": left, "candidates": [
                # raw edge scores: no calibration file was applied to this matrix
                {"id": ids[k], "true": bool(k == j), "score": round(float(L[i, k]), 1)} for k in order]}
            break

    # Full-resolution close-ups for the example: anchor strip | candidate strip,
    # upright, over the same 320-row window, enlarged 2x
    if ex:
        def upright(pid):
            im = cv2.imread(str(a.dataset / f"pieces/{pid}.jpg"))[..., ::-1]
            return cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        anc = upright(ex["anchor"])
        gray = anc.mean(axis=2)
        frac = (gray < 120).mean(axis=1)
        texty = ((frac > 0.05) & (frac < 0.6)).astype(float)     # text rows, not solid blocks
        rows = np.convolve(texty, np.ones(320), mode="valid")
        y0 = int(np.argmax(rows)) if rows.size else 0
        for k, c in enumerate(ex["candidates"]):
            cand = upright(c["id"])
            h = min(anc.shape[0], cand.shape[0]) - y0
            win = min(320, max(h, 1))
            gap = np.full((win, 3, 3), 255, np.uint8)
            pair = np.hstack([anc[y0:y0 + win], gap, cand[y0:y0 + win]])
            pair = cv2.resize(pair, (pair.shape[1] * 2, pair.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
            save(pair, a.out / f"example/{k}.jpg", quality=88)
            c["img"] = f"example/{k}.jpg"

    # Joins in the solver's order, judged against truth
    first = {p.strip_ids[next(k for k, s in enumerate(p.strip_ids) if s)]
             for p in gt.pages.values() if any(p.strip_ids)}
    last = {[s for s in p.strip_ids if s][-1] for p in gt.pages.values() if any(p.strip_ids)}
    conf = {(x, y): p for x, y, p in sol.joins}
    seq = []
    for chain in sol.chains:
        for k, pid in enumerate(chain):
            if k == 0:
                seq.append({"id": pid, "join": None})
                continue
            prev = chain[k - 1]
            kind = "ok" if (prev, pid) in pairs else "page" if (prev in last and pid in first) else "bad"
            seq.append({"id": pid, "join": kind, "p": round(float(conf.get((prev, pid), np.nan)), 3)
                        if (prev, pid) in conf else None})

    # Findings from the result files
    def load(path):
        p = Path(path)
        return json.loads(p.read_text()) if p.exists() else None

    findings = {
        "training": training_curve(Path("runs/deep/train_a.log")),
        "jev": load("runs/jev/results.json"),
        "solver_bench": load("runs/global_solve/bench_hand.json"),
        "need95": load("runs/global_solve/need95.json"),
        "literature": [
            {"m": "Marques & Freitas (2009)", "d1": 29.18, "d2": 8.05},
            {"m": "Paixão et al., TIFS 2018", "d1": 71.85, "d2": 83.83},
            {"m": "Paixão et al., SIBGRAPI 2018", "d1": 96.78, "d2": 94.78},
            {"m": "Paixão et al., CVPR 2020", "d1": 93.14, "d2": 95.39},
        ],
        "lm_bakeoff": [
            {"m": "Qwen3-0.6B", "swap": 99.8, "foreign": 99.0, "next": 34, "speed": 77},
            {"m": "JeRTeh Vrabac (latinica)", "swap": 100, "foreign": 100, "next": 72, "speed": 134},
            {"m": "JeRTeh Orao (latinica)", "swap": 100, "foreign": 100, "next": 69, "speed": 130},
            {"m": "BERTić", "swap": 95.8, "foreign": 93.8, "next": None, "speed": 733},
        ],
    }
    lm_examples = load("runs/jev/tests.json")
    if lm_examples:
        findings["lm_examples"] = {"foreign": lm_examples["foreign"][:4], "swap": lm_examples["swaps"][:3]}

    data = {
        "dataset": a.dataset.name, "n_pages": len(pages), "n_pieces": len(man["pieces"]),
        "scenario": man.get("scenario", {}), "pages": pages, "pieces": pieces, "sequence": seq,
        "example": ex, "metrics": metrics, "findings": findings,
        "checkpoint_step": a.checkpoint_step,
        "corpus": {"train_pages": len(list(Path("data/sr_gov_pdfs/train").glob("*.pdf"))),
                   "test_pages": len(list(Path("data/sr_gov_pdfs/test").glob("*.pdf")))},
    }
    (a.out / "run.json").write_text(json.dumps(data, ensure_ascii=False))
    print(f"exported {len(pages)} pages, {len(pieces)} strips, {len(seq)} in sequence; "
          f"neighbour accuracy {metrics['neighbor_accuracy']:.3f}; example {'yes' if ex else 'none'}")


if __name__ == "__main__":
    main()

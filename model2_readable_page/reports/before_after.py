"""Before/after panels from the final frozen-test run: Phase 1's butt-joined page (today) next to
Stage 2's page (A4 frame, filler, red = inferred ink), plus a zoomed crop of each and both texts.

usage: uv run --with rapidfuzz --with pymupdf --with scikit-learn python model2_readable_page/reports/before_after.py
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from a4_compose import build  # noqa: E402
from run_pipeline import words  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DS, F = ROOT / "runs/stage2/frozen_test", ROOT / "runs/stage2/final"
OUT = F / "before_after"


def rec(text, ref):
    r = words(ref)
    return sum((words(text) & r).values()) / max(1, sum(r.values()))


def label(img, s):
    img = img.copy()
    cv2.putText(img, s, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5, cv2.LINE_AA)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = json.loads((DS / "ground_truth.json").read_text())
    params = json.loads((DS / "generator_params.json").read_text())
    chains = json.load(open(F / "frozen_full/stage1_pages.json"))["chains"]
    full = json.load(open(F / "frozen_full/texts.json")); today = json.load(open(F / "frozen_today/texts.json"))
    z = np.load(ROOT / "runs/stage2/frozen_test_compat.npz")
    rows = []
    for n in full:
        c = chains[int(n[1:])]
        pid, k = Counter(gt["pieces"][s]["page_id"] for s in c if s in gt["pieces"]).most_common(1)[0]
        if len(c) >= 30 and k / len(c) >= 0.95:                       # whole, single pages
            ref = gt["pages"][pid]["text"]
            rows.append((rec(full[n], ref), n, pid, rec(today[n], ref)))
    rows.sort()
    pick = [rows[-1], rows[len(rows) // 2], rows[len(rows) // 6]]       # best, median, weak
    report = []
    for tag, (rf, n, pid, rt) in zip(["best", "median", "weak"], pick):
        g = {"pages": {n: {"strip_ids": chains[int(n[1:])]}}, "pieces": gt["pieces"]}
        r = build(DS, g, z, n, params["dpi"], params["strip_mm"], 3)
        before = cv2.cvtColor(r["compose"], cv2.COLOR_GRAY2BGR) if r["compose"].ndim == 2 else r["compose"]
        after = cv2.imread(str(F / "frozen_full/pages" / f"{n}_red.png"))
        h = max(before.shape[0], after.shape[0])
        pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        sep = np.full((h, 40, 3), 255, np.uint8)
        panel = np.hstack([pad(label(before, f"BEFORE (today) - words read {rt:.0%}")), sep,
                           pad(label(after, f"AFTER (Stage 2) - words read {rf:.0%}"))])
        cv2.imwrite(str(OUT / f"{tag}_{n}_page.jpg"), cv2.resize(panel, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        # zoom: same relative window (upper third, left half) from each, full resolution
        def crop(im):
            H, W = im.shape[:2]
            return im[int(0.18 * H):int(0.18 * H) + 700, int(0.08 * W):int(0.08 * W) + 1100]
        a, b = crop(before), crop(after)
        zh = max(a.shape[0], b.shape[0])
        zp = lambda im: cv2.copyMakeBorder(im, 0, zh - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.imwrite(str(OUT / f"{tag}_{n}_zoom.jpg"), np.vstack([zp(label(a, "BEFORE")), np.full((30, a.shape[1], 3), 255, np.uint8)[:, :a.shape[1]] if False else np.full((30, max(a.shape[1], b.shape[1]), 3), 255, np.uint8)[:, :a.shape[1]], zp(label(b, "AFTER"))[:, :a.shape[1]]]),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        lines = lambda t: [l for l in t.splitlines() if len(l.strip()) > 25][3:7]
        report.append({"tag": tag, "group": n, "page": pid, "recall_today": round(rt, 3), "recall_stage2": round(rf, 3),
                       "truth": lines(gt["pages"][pid]["text"]), "today": lines(today[n]), "stage2": lines(full[n])})
    (OUT / "examples.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

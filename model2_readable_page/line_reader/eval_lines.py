"""Page-level kill-test measure for the pilot recogniser, on PDF line boxes.

Reads each dev line (make_lines.py output) with the trained CRNN and with
Tesseract (--psm 7, same crop), joins a page's lines in PDF order and scores
the page text against the ground truth exactly as kill_test.py does (word
recall, CER, within-1-edit recall). Both engines get the same line boxes, so
the comparison between them is fair; the absolute numbers leave out line
finding, which the full-page kill test included.

usage (from repo root):
  uv run --with rapidfuzz python model2_readable_page/line_reader/eval_lines.py \
      --model runs/stage2/rec_pilot/model.pt --dev data/stage2_lines/dev,data/stage2_lines/dev_j25
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from train_lines import CRNN, ROOT, Lines, collate, decode  # noqa: E402
from strip.ocr import normalize_script  # noqa: E402
from strip.weights import torch_load  # noqa: E402

TESSDATA = ROOT / "models" / "tessdata"


def norm(s):
    return re.sub(r"\s+", " ", s.replace("­", "").replace("-\n", "")).strip()


def words(s):
    return Counter(w.lower() for w in re.findall(r"\w+", s) if len(w) > 1)


def score(hyp, ref):
    h, r = norm(hyp), norm(ref)
    wr, wh = words(ref), words(hyp)
    ref_w = [w for w in wr.elements() if len(w) >= 4]
    hyp_w = list(wh)
    near = (sum(process.extractOne(w, hyp_w, scorer=Levenshtein.distance, score_cutoff=1) is not None
                for w in ref_w) / len(ref_w)) if ref_w and hyp_w else 0.0
    return {"cer": Levenshtein.distance(h, r) / max(1, len(r)),
            "word_recall": sum((wr & wh).values()) / max(1, sum(wr.values())), "near_recall": near}


def tess_line(path: Path) -> str:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    im = cv2.copyMakeBorder(im, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    ok, png = cv2.imencode(".png", im)
    out = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", "-l", "srp+srp_latn+eng",
                          "--tessdata-dir", str(TESSDATA)], input=png.tobytes(), capture_output=True,
                         env={"OMP_THREAD_LIMIT": "1", "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin"})
    return normalize_script(out.stdout.decode("utf-8", "replace").strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/stage2/rec_pilot/model.pt")
    ap.add_argument("--dev", default="data/stage2_lines/dev")
    ap.add_argument("--gt", default="runs/stage2/kill_dev/ground_truth.json")
    ap.add_argument("--tesseract", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ck = torch_load(ROOT / a.model)
    charset = ck["charset"]
    model = CRNN(len(charset) + 1)
    model.load_state_dict(ck["model"]); model.eval()
    gt = json.loads((ROOT / a.gt).read_text())["pages"]
    results = {}
    for d in a.dev.split(","):
        d = ROOT / d
        rows = [json.loads(l) for l in open(d / "labels.jsonl")]
        items = [(d / "img" / r["file"], r["text"]) for r in rows]
        dl = torch.utils.data.DataLoader(Lines(items, charset, False), batch_size=48, collate_fn=collate)
        hyp = [""] * len(rows)
        with torch.no_grad():
            for X, _, ws, ids in dl:
                for i, h in zip(ids, decode(model(X).log_softmax(-1), [w // 4 for w in ws], charset)):
                    hyp[i] = normalize_script(h)
        engines = {"crnn": hyp}
        if a.tesseract:
            with ThreadPoolExecutor(16) as ex:
                engines["tesseract"] = list(ex.map(tess_line, [p for p, _ in items]))
        for eng, hs in engines.items():
            pages = {}
            for r, h in zip(rows, hs):
                pages.setdefault((r["render"], r["page"]), []).append((r["line"], h))
            for (render, page), ls in pages.items():
                txt = "\n".join(h for _, h in sorted(ls))
                results.setdefault(f"{d.name}/{render}/{eng}", []).append(score(txt, gt[page]["text"]))
    print("pages; word recall median (mean) | CER median | pages >= 0.90 | within-1-edit median")
    summary = {}
    for k, v in sorted(results.items()):
        w = np.array([x["word_recall"] for x in v]); c = np.array([x["cer"] for x in v])
        n = np.array([x["near_recall"] for x in v])
        summary[k] = {"n": len(v), "recall_median": float(np.median(w)), "recall_mean": float(w.mean()),
                      "cer_median": float(np.median(c)), "pages_ge_090": int((w >= 0.9).sum()),
                      "near_median": float(np.median(n))}
        print(f"{k:34s} {len(v):3d}  {np.median(w):.3f} ({w.mean():.3f}) | {np.median(c):.3f} | "
              f"{(w >= 0.9).sum()}/{len(w)} | {np.median(n):.3f}")
    if a.out:
        (ROOT / a.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

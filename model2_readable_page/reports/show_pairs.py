"""HTML sheet of dev line images with the truth, the pilot CRNN's reading and
Tesseract's, for judging by eye. Output goes to model2_readable_page/out_pairs/ (not committed).

usage: uv run --with rapidfuzz python model2_readable_page/reports/show_pairs.py --n 16
"""
from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path += [str(d) for m in ("model1_reassembly", "model2_readable_page")      # sibling projects
             for d in sorted((Path(__file__).resolve().parents[2] / m).iterdir()) if d.is_dir()]

import argparse
import base64
import html
import json
import random
import sys
from pathlib import Path

import cv2
import torch
from eval_lines import tess_line  # noqa: E402
from train_lines import CRNN, ROOT, Lines, collate, decode  # noqa: E402
from strip.ocr import normalize_script  # noqa: E402
from strip.weights import torch_load  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/stage2/rec_pilot/model.pt")
    ap.add_argument("--dev", default="data/stage2_lines/dev_j25")
    ap.add_argument("--render", default="ink")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    d = ROOT / a.dev
    rows = [json.loads(l) for l in open(d / "labels.jsonl")]
    rows = [r for r in rows if r["render"] == a.render and len(r["text"]) >= 25]
    rows = random.Random(a.seed).sample(rows, a.n)
    ck = torch_load(ROOT / a.model)
    cs = ck["charset"]
    m = CRNN(len(cs) + 1); m.load_state_dict(ck["model"]); m.eval()
    items = [(d / "img" / r["file"], r["text"]) for r in rows]
    X, _, ws, _ = collate([Lines(items, cs, False)[i] for i in range(len(items))])
    with torch.no_grad():
        crnn = [normalize_script(h) for h in decode(m(X).log_softmax(-1), [w // 4 for w in ws], cs)]
    tess = [tess_line(p) for p, _ in items]
    out = ROOT / "model2_readable_page/out_pairs"
    out.mkdir(parents=True, exist_ok=True)

    def cer(h, r):
        return Levenshtein.distance(h, r) / max(1, len(r))

    blocks = []
    for (p, truth), c, t in zip(items, crnn, tess):
        truth = normalize_script(truth)
        ok, png = cv2.imencode(".png", cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
        b64 = base64.b64encode(png.tobytes()).decode()
        blocks.append(f"""<div class=item><img src="data:image/png;base64,{b64}">
<table><tr><th>truth</th><td>{html.escape(truth)}</td><td></td></tr>
<tr><th>new model</th><td>{html.escape(c)}</td><td class=n>CER {cer(c, truth):.2f}</td></tr>
<tr><th>Tesseract</th><td>{html.escape(t)}</td><td class=n>CER {cer(t, truth):.2f}</td></tr></table></div>""")
    page = f"""<!doctype html><meta charset=utf-8><title>Line reading pairs</title>
<style>body{{font:14px/1.4 -apple-system,sans-serif;margin:16px;background:#fff;color:#111}}
.item{{margin:0 0 22px;padding-bottom:12px;border-bottom:1px solid #ddd}}img{{max-width:100%;border:1px solid #ccc}}
th{{text-align:left;width:90px;color:#666;font-weight:500;vertical-align:top}}td{{font-family:ui-monospace,monospace}}
td.n{{color:#666;white-space:nowrap;padding-left:12px}}</style>
<h2>Dev lines, {a.render} rendering, 2.5 px placement jitter ({a.n} random lines of 25+ characters)</h2>
<p>Model: {a.model}. Same crop for both engines. Script normalised to the line's majority script.</p>
{''.join(blocks)}"""
    f = out / f"pairs_{a.render}.html"
    f.write_text(page)
    print(f)


if __name__ == "__main__":
    main()
